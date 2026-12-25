//! Georeferencing from 1-D Zarr coordinate arrays (#369):
//! - X / Y coordinate variable discovery (by dimension names, CF `axis`/`standard_name`, and
//!   TiTiler fallback name lists)
//! - 1-D coordinate array reading through the codec chain
//! - Strict regularity check (refusing irregular or curvilinear grids by name and index)
//! - Half-cell-center affine derivation (handling ascending & descending Y by sign)
//! - `0..360` longitude normalization to `-180..180` reusing `cogzilla_proj::normalize_geographic_lon`

use std::sync::Arc;

use cogzilla_proj::{CrsModel, LonDomain, Projection, normalize_geographic_lon};
use cogzilla_raster::{Affine2D, AxisDirection, AxisTopology};
use serde_json::Value;

use crate::crs::{ZarrCrs, has_longitude_x, resolve_crs, resolve_crs_with_units_inner};
use crate::curvilinear::CurvilinearGrid2D;
use crate::{
    ArrangedDims, ArrayMeta, GroupView, SampleType, ZarrCaps, ZarrError, ZarrStore, arrange_dims,
    decode_string_chunk,
};

const X_NAMES: &[&str] = &[
    "x",
    "X",
    "lon",
    "LON",
    "longitude",
    "LONGITUDE",
    "long",
    "nav_lon",
    "xc",
];
const Y_NAMES: &[&str] = &[
    "y", "Y", "lat", "LAT", "latitude", "LATITUDE", "nav_lat", "yc",
];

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
    /// Number of distinct samples, each with one cell, in a 360° turn of a global longitude axis.
    /// A duplicate endpoint (`0` and `360`) counts once. Set by [`Self::close_longitude_seam`].
    turn: Option<u32>,
}

fn validate_axis_values(dim: &str, vals: &[f64]) -> Result<(), ZarrError> {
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
            detail: format!(
                "duplicate or invalid coordinate spacing ({} -> {})",
                vals[0], vals[1]
            ),
        });
    }
    let ascending = d0 > 0.0;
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
                    if ascending {
                        "strictly increasing"
                    } else {
                        "strictly decreasing"
                    }
                ),
            });
        }
    }
    Ok(())
}

impl RectilinearAxis {
    /// Validate strict monotonicity (ascending or descending) and finite values.
    pub fn from_centers(dim: &str, vals: &[f64]) -> Result<Self, ZarrError> {
        validate_axis_values(dim, vals)?;
        let ascending = vals[1] > vals[0];
        let mut steps: Vec<_> = vals.windows(2).map(|v| (v[1] - v[0]).abs()).collect();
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
            turn: None,
        })
    }

    /// Join the ends of a global longitude axis so its cells cover exactly one 360° turn.
    ///
    /// Outer edges extrapolated from the end spacings of an uneven axis overlap or miss each other
    /// across the seam. They move to the circular midpoint between the last and first centers,
    /// which also become interpolation neighbours. Regional axes stay bounded, as do evenly spaced
    /// axes centred on ±180°, which keep the half-cell clamp of [`LonDomain`] (#862).
    ///
    /// Declared CF bounds own their cells: a gap between them stays a gap, and the seam only moves
    /// within the overlap of the end cells. So a longitude claimed by one declared cell always
    /// belongs to it, even when the center across the seam is nearer. Interpolation still runs
    /// between centers, in the pixel coordinates those cells define.
    ///
    /// Call this only for axes in degrees of longitude.
    pub fn close_longitude_seam(&mut self) {
        let n = self.centers.len();
        let (first, last) = (self.centers[0], self.centers[n - 1]);
        let dir = if self.ascending { 1.0 } else { -1.0 };
        let center_span = (last - first).abs();
        let width = self.max_val - self.min_val;
        let cell = width / n as f64;
        let eps_turn = 4.0 * f64::from(f32::EPSILON) * 360.0;
        let full = |span: f64| (span - 360.0).abs() <= eps_turn;
        if full(center_span) {
            // Whatever the bounds say, the last sample repeats the first. Merge its cell into the
            // first one and leave an empty cell behind, so sampling and areas agree.
            let hi = self.edge(n - 1);
            self.set_outer_edges(hi - dir * 360.0, hi);
            self.turn = Some(n as u32 - 1);
            return;
        }
        // Declared bounds are authoritative about a gap; extrapolated edges are estimates and
        // use the global threshold of `LonDomain::from_bounds`.
        let declared = self.edges.is_some();
        let min_width = 360.0 - if declared { eps_turn } else { 0.5 * cell };
        if width < min_width || center_span > 360.0 {
            return;
        }
        let gap = 360.0 - center_span;
        let (half_first, half_last) = (dir * (first - self.edge_lo), dir * (self.edge_hi - last));
        // One coarse end spacing can extrapolate a regional axis past 360°, as in
        // `[0, 10, 20, 30, 270]`. Closing the turn must not stretch either end cell to more than
        // twice what its own spacing, or the typical one, suggests.
        let plausible = |half: f64| 0.5 * gap <= (2.0 * half).max(self.median_step);
        if !declared && !(plausible(half_first) && plausible(half_last)) {
            // The extrapolated end cells may still not reach past each other.
            self.set_outer_edges(
                first - dir * half_first.min(0.5 * gap),
                last + dir * half_last.min(0.5 * gap),
            );
            return;
        }
        let on_antimeridian = |x: f64| (x.abs() - 180.0).abs() <= (1e-3 * cell).max(1e-9);
        if full(width) && (on_antimeridian(first) || on_antimeridian(last)) && self.is_even(gap) {
            return;
        }
        let (lo, hi) = if !declared || !full(width) {
            let mut seam = dir * first - 0.5 * gap;
            if declared {
                seam = seam.clamp(dir * self.edge_lo, dir * self.edge_hi - 360.0);
            }
            (dir * seam, dir * (seam + 360.0))
        } else {
            // Snap float32 roundoff so accepted periodic extents span an exact 360°.
            (self.edge_lo, self.edge_lo + dir * 360.0)
        };
        if dir * lo > dir * first
            || dir * hi < dir * last
            || (declared && (dir * lo >= dir * self.edge(1) || dir * hi <= dir * self.edge(n - 1)))
        {
            return;
        }
        self.set_outer_edges(lo, hi);
        self.turn = Some(n as u32);
    }

    /// Move the outer edges in axis order. Edges equal to an inner one leave an empty cell.
    fn set_outer_edges(&mut self, lo: f64, hi: f64) {
        if let Some(edges) = &mut self.edges {
            edges[0] = lo;
            edges[self.centers.len()] = hi;
        }
        self.edge_lo = lo;
        self.edge_hi = hi;
        self.min_val = lo.min(hi);
        self.max_val = lo.max(hi);
    }

    /// Whether all centers, `gap` across the seam, and declared cells are equally spaced.
    fn is_even(&self, gap: f64) -> bool {
        // Coordinates stored as float32 carry up to a few ulps of 360.
        let tol = (1e-3 * self.median_step).max(4.0 * f64::from(f32::EPSILON) * 360.0);
        let even = |step: f64| (step.abs() - self.median_step).abs() <= tol;
        let all_even = |v: &[f64]| v.windows(2).all(|w| even(w[1] - w[0]));
        even(gap) && all_even(&self.centers) && self.edges.as_deref().is_none_or(all_even)
    }

    /// Whether this is a global longitude axis whose last and first cells are neighbours.
    #[inline]
    pub fn is_periodic(&self) -> bool {
        self.turn.is_some()
    }

    /// Number of leading cells with an extent. Below `centers.len()` only when a duplicate
    /// longitude endpoint was merged into the first cell.
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.turn.map_or(self.centers.len(), |n| n as usize)
    }

    #[cfg(test)]
    fn with_bounds(self, dim: &str, bounds: &[f64]) -> Result<Self, ZarrError> {
        self.with_bounds_with_dtype(dim, bounds, SampleType::Float64)
    }

    fn with_bounds_with_dtype(
        mut self,
        dim: &str,
        bounds: &[f64],
        dtype: SampleType,
    ) -> Result<Self, ZarrError> {
        if bounds.len() / 2 != self.centers.len() || !bounds.len().is_multiple_of(2) {
            return Err(ZarrError::InvalidSelection {
                detail: format!("invalid cell bounds length for {dim}"),
            });
        }
        let (eps, min_subnormal) = match dtype {
            SampleType::Float16 => (
                half::f16::EPSILON.to_f64(),
                half::f16::from_bits(1).to_f64(),
            ),
            SampleType::Float32 => (f32::EPSILON as f64, f32::from_bits(1) as f64),
            _ => (f64::EPSILON, f64::from_bits(1)),
        };
        let mut edges: Vec<f64> = Vec::with_capacity(self.centers.len() + 1);
        let mut prev_width: Option<f64> = None;
        for (i, (&center, &[a, b])) in self
            .centers
            .iter()
            .zip(bounds.as_chunks::<2>().0)
            .enumerate()
        {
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
                    detail: format!(
                        "invalid or non-contiguous CF bounds [{a}, {b}] for center {center}"
                    ),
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
        for v in self
            .centers
            .iter_mut()
            .chain(self.edges.iter_mut().flatten())
        {
            *v += delta;
        }
        self.edge_lo += delta;
        self.edge_hi += delta;
        self.min_val += delta;
        self.max_val += delta;
    }

    /// Split `val` into a coordinate within the axis and the whole turns that separate them, in
    /// cells. Zero turns unless the axis is periodic.
    #[inline]
    fn fold_coord(&self, val: f64) -> (f64, f64) {
        let Some(n) = self.turn else {
            return (val, 0.0);
        };
        let turns = ((val - self.min_val) / 360.0).floor();
        let cells = if self.ascending { turns } else { -turns } * f64::from(n);
        (val - 360.0 * turns, cells)
    }

    /// Split `pos` into a position within the axis and the whole turns that separate them, in
    /// degrees. The inverse of [`Self::fold_coord`].
    #[inline]
    fn fold_position(&self, pos: f64) -> (f64, f64) {
        let Some(n) = self.turn.map(f64::from) else {
            return (pos, 0.0);
        };
        let turns = (pos / n).floor();
        let degrees = if self.ascending { 360.0 } else { -360.0 } * turns;
        (pos - turns * n, degrees)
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

    /// Map a coordinate to a fractional cell coordinate that is linear inside every cell
    /// (`[edge(i), edge(i + 1)] -> [i, i + 1]`), so distances are proportional to covered area.
    ///
    /// Use [`Self::coord_to_pixel`] for resampling, where `i + 0.5` must be the center of sample
    /// `i`. Periodic longitude axes continue by [`Self::cell_count`] cells per 360° turn; other
    /// axes extend their end cells.
    pub fn coord_to_cell(&self, val: f64) -> f64 {
        let n = self.cell_count();
        let (val, turn_cells) = self.fold_coord(val);
        // Last cell whose leading edge does not lie beyond `val`.
        let (mut i, mut end) = (0, n - 1);
        while i < end {
            let mid = (i + end).div_ceil(2);
            let edge = self.edge(mid);
            if (self.ascending && edge <= val) || (!self.ascending && edge >= val) {
                i = mid;
            } else {
                end = mid - 1;
            }
        }
        let (start, stop) = (self.edge(i), self.edge(i + 1));
        i as f64 + (val - start) / (stop - start) + turn_cells
    }

    /// Inverse of [`Self::coord_to_cell`].
    pub fn cell_to_coord(&self, pos: f64) -> f64 {
        let n = self.cell_count();
        let (pos, turn) = self.fold_position(pos);
        let i = (pos.floor().max(0.0) as usize).min(n - 1);
        let (start, stop) = (self.edge(i), self.edge(i + 1));
        start + (pos - i as f64) * (stop - start) + turn
    }

    /// Edges between cells of different widths, in ascending order: the only coordinates where
    /// [`Self::coord_to_cell`] bends. On periodic axes these repeat every 360°.
    pub fn uneven_edges(&self) -> Vec<f64> {
        let n = self.cell_count();
        let width = |i: usize| (self.edge(i + 1) - self.edge(i)).abs();
        let differ = |a: f64, b: f64| (a - b).abs() > 1e-9 * a.max(b);
        let mut out = Vec::new();
        if self.is_periodic() && differ(width(n - 1), width(0)) {
            out.push(self.edge(0));
        }
        out.extend(
            (1..n)
                .filter(|&i| differ(width(i - 1), width(i)))
                .map(|i| self.edge(i)),
        );
        if !self.ascending {
            out.reverse();
        }
        out
    }

    /// Map fractional pixel coordinate `pos` (`0.5` = center of pixel `0`) to CRS coordinate.
    ///
    /// Integers are cell edges. On periodic axes, positions continue a whole turn away.
    #[inline]
    pub fn pixel_to_coord(&self, pos: f64) -> f64 {
        let n = self.centers.len();
        let (pos, turn) = self.fold_position(pos);
        if let Some(edges) = &self.edges {
            let i = (pos.floor() as usize).min(n - 1);
            let t = pos - i as f64 - 0.5;
            let half = if t < 0.0 {
                self.centers[i] - edges[i]
            } else {
                edges[i + 1] - self.centers[i]
            };
            return self.centers[i] + 2.0 * t * half + turn;
        }
        let coord = if pos <= 0.5 {
            self.centers[0] + 2.0 * (pos - 0.5) * (self.centers[0] - self.edge_lo)
        } else if pos >= (n as f64) - 0.5 {
            let last = self.centers[n - 1];
            last + 2.0 * (pos - ((n as f64) - 0.5)) * (self.edge_hi - last)
        } else {
            let i = ((pos - 0.5).floor() as usize).min(n - 2);
            let t = (pos - 0.5) - (i as f64);
            self.centers[i] + t * (self.centers[i + 1] - self.centers[i])
        };
        coord + turn
    }

    /// Map CRS coordinate `val` to fractional pixel coordinate via sign-aware O(log N) binary search.
    /// The inverse of [`Self::pixel_to_coord`].
    #[inline]
    pub fn coord_to_pixel(&self, val: f64) -> f64 {
        let (val, turn_cells) = self.fold_coord(val);
        self.coord_to_pixel_within(val) + turn_cells
    }

    #[inline]
    fn coord_to_pixel_within(&self, val: f64) -> f64 {
        let n = self.centers.len();
        if let Some(edges) = &self.edges {
            let precedes = |x| if self.ascending { x <= val } else { x >= val };
            let i = edges
                .partition_point(|&x| precedes(x))
                .saturating_sub(1)
                .min(self.cell_count() - 1);
            let center = self.centers[i];
            let half = if precedes(center) {
                edges[i + 1] - center
            } else {
                center - edges[i]
            };
            if half == 0.0 {
                return i as f64 + (val - edges[i]) / (edges[i + 1] - edges[i]);
            }
            return i as f64 + 0.5 + 0.5 * (val - center) / half;
        }
        let (first, last) = (self.centers[0], self.centers[n - 1]);
        if (self.ascending && val < first) || (!self.ascending && val > first) {
            return 0.5 + 0.5 * (val - first) / (first - self.edge_lo);
        }
        if (self.ascending && val > last) || (!self.ascending && val < last) {
            return ((n as f64) - 0.5) + 0.5 * (val - last) / (self.edge_hi - last);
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
                if !has_longitude_x(&self.crs.model) {
                    return LonDomain::Unwrapped;
                }
                let (lo, hi) = (rect.x.min_val, rect.x.max_val);
                let domain = LonDomain::from_bounds(lo, hi, self.width);
                let Some((_, _, px)) = domain.global_extent() else {
                    return domain;
                };
                // `from_bounds` treats a gap below half a pixel as global and clamps longitudes in
                // the half cell at ±180°. Both would override edges that `close_longitude_seam`
                // settled, so pass it a negligible pixel width then.
                let near_antimeridian = |d: f64| d > 0.0 && d <= 0.5 * px;
                let settled = if rect.x.is_periodic() {
                    near_antimeridian(lo + 180.0) || near_antimeridian(180.0 - hi)
                } else {
                    hi - lo < 360.0 - 4.0 * f64::from(f32::EPSILON) * 360.0
                };
                if settled {
                    LonDomain::from_bounds(lo, hi, u32::MAX)
                } else {
                    domain
                }
            }
            ZarrGrid::Curvilinear2D(_) => LonDomain::Unwrapped,
        }
    }

    /// Only geographically separable longitude axes have circular neighbours.
    pub fn longitude_axis(&self) -> Option<cogzilla_raster::LongitudeAxis> {
        if !has_longitude_x(&self.crs.model) {
            return None;
        }
        if let ZarrGrid::Rectilinear1D(rect) = &self.grid {
            let direction = if rect.x.ascending {
                AxisDirection::Ascending
            } else {
                AxisDirection::Descending
            };
            let topology = match rect.x.turn {
                Some(turn) => AxisTopology::Periodic {
                    period: 360.0,
                    unique_samples: turn as usize,
                },
                None => AxisTopology::Bounded,
            };
            return Some(cogzilla_raster::LongitudeAxis {
                direction,
                topology,
            });
        }
        let w = f64::from(self.width);
        let (edges, centers) = match &self.grid {
            ZarrGrid::Regular(aff) if aff.is_axis_aligned() => {
                let x = |i| aff.a * i + aff.c;
                ([x(0.), x(w)], [x(0.5), x(w - 0.5)])
            }
            _ => return None,
        };
        Some(cogzilla_raster::LongitudeAxis::from_samples(
            edges,
            centers,
            self.width as usize,
        ))
    }

    pub fn x_topology(&self) -> AxisTopology {
        self.longitude_axis()
            .map(|axis| axis.topology)
            .unwrap_or_default()
    }

    #[inline]
    pub fn sampling_column(&self, col: f64) -> f64 {
        self.longitude_axis().map_or(col, |axis| axis.pixel(col))
    }

    /// Returns `Some(min_lon)` when this is a Geographic 1-D grid in `0..360` longitude domain.
    #[inline]
    pub fn geographic_0_360_min_lon(&self) -> Option<f64> {
        self.lon_domain().wrap_below()
    }

    /// Returns `Some(max_lon)` when this is a Geographic 1-D grid in negative `[-360..0]` domain.
    #[inline]
    pub fn geographic_neg_180_max_lon(&self) -> Option<f64> {
        self.lon_domain().wrap_above()
    }

    /// Map native CRS `(sx, sy)` to fractional pixel coordinate `(col, row)`, wrapping `0..360` or
    /// `-180..0` geographic longitudes (and applying the `#862` global half-cell clamp) when needed.
    #[inline]
    pub fn crs_to_pixel(&self, sx: f64, sy: f64) -> Option<(f64, f64)> {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let sx = self.lon_domain().wrap(sx);
        self.crs_to_pixel_unwrapped(sx, sy)
            .map(|(col, row)| (self.sampling_column(col), row))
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
        match &self.grid {
            ZarrGrid::Curvilinear2D(curv) => curv.crs_to_pixel_with_cursor(sx, sy, cursor),
            _ => self.crs_to_pixel(sx, sy),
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

    /// Like [`Self::crs_to_pixel_unwrapped`], but linear in the CRS between cell edges on
    /// rectilinear grids, for measuring covered areas and lengths instead of sampling.
    #[inline]
    pub fn crs_to_cell_unwrapped(&self, sx: f64, sy: f64) -> Option<(f64, f64)> {
        match &self.grid {
            ZarrGrid::Rectilinear1D(rect) => (sx.is_finite() && sy.is_finite())
                .then(|| (rect.x.coord_to_cell(sx), rect.y.coord_to_cell(sy))),
            _ => self.crs_to_pixel_unwrapped(sx, sy),
        }
    }

    /// Inverse of [`Self::crs_to_cell_unwrapped`].
    #[inline]
    pub fn cell_to_crs(&self, col: f64, row: f64) -> (f64, f64) {
        match &self.grid {
            ZarrGrid::Rectilinear1D(rect) => (rect.x.cell_to_coord(col), rect.y.cell_to_coord(row)),
            _ => self.pixel_to_crs(col, row),
        }
    }

    /// Map WGS84 `(lon, lat)` degrees to fractional pixel coordinate `(col, row)`.
    #[inline]
    pub fn lonlat_to_pixel(&self, lon: f64, lat: f64) -> Option<(f64, f64)> {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 + 1e-9 {
            return None;
        }
        let (sx, sy) = self.crs.model.from_lonlat_deg_raw(lon, lat);
        self.crs_to_pixel(sx, sy)
    }

    /// Compute half-open covering pixel rectangle `[x0, y0, x1, y1]` (`[x0..x1) × [y0..y1)`,
    /// clamped to `[0..width, 0..height]`) for a bounding box in this grid's native CRS.
    ///
    /// Prefer [`Self::covering_pixel_window_for_crs_bbox`] for a typed
    /// [`cogzilla_raster::PixelWindow`].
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
                    (a < b)
                        .then(|| self.cover_unwrapped(a, min_y, b, max_y))
                        .flatten()
                })
                .reduce(|a, b| {
                    [
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ]
                });
        }
        let domain = self.lon_domain();
        self.cover_unwrapped(domain.wrap(min_x), min_y, domain.wrap(max_x), max_y)
    }

    /// Compute the checked half-open covering [`cogzilla_raster::PixelWindow`] for a bounding box
    /// in this grid's native CRS.
    #[inline]
    pub fn covering_pixel_window_for_crs_bbox(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Option<cogzilla_raster::PixelWindow> {
        self.covering_pixel_bounds_for_crs_bbox(min_x, min_y, max_x, max_y)
            .and_then(cogzilla_raster::PixelWindow::from_xy_bounds)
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
        self.crs
            .model
            .ground_resolution_m(
                self.pixel_to_crs(cx, cy),
                self.pixel_to_crs(cx + 1.0, cy),
                self.pixel_to_crs(cx, cy + 1.0),
            )
            .unwrap_or(0.0)
    }

    /// Outer WGS84 geographic bounding box `[min_lon, min_lat, max_lon, max_lat]`.
    pub fn wgs84_bounds(&self) -> [f64; 4] {
        if self.crs.model.is_wgs84_degrees()
            && self
                .native_x_span()
                .is_some_and(|(lo, hi)| hi - lo >= 360.0 - 1e-6)
        {
            return [-180.0, self.bounds[1], 180.0, self.bounds[3]];
        }
        if !matches!(self.grid, ZarrGrid::Curvilinear2D(_))
            && let Some(bounds) = cogzilla_proj::rotated_wgs84_bounds(&self.crs.model, self.bounds)
        {
            return bounds;
        }
        match &self.grid {
            ZarrGrid::Regular(aff) => self
                .crs
                .model
                .wgs84_bounds(aff, None, self.width, self.height)
                .to_unwrapped_bounds()
                .to_array(),
            ZarrGrid::Rectilinear1D(_) if self.crs.model.is_wgs84_degrees() => self.bounds,
            ZarrGrid::Rectilinear1D(_) => self.sample_edge_wgs84_bounds(),
            ZarrGrid::Curvilinear2D(curv) => self.curvilinear_wgs84_bounds(curv),
        }
    }

    /// A curvilinear footprint need not fill its native box, so look each pole up in the grid
    /// itself, on every turn of a rotated longitude.
    fn curvilinear_wgs84_bounds(&self, curv: &crate::CurvilinearGrid2D) -> [f64; 4] {
        let model = &self.crs.model;
        let mut bounds = curv.wgs84_bounds(model);
        if !matches!(model.projection(), Projection::RotatedPole(_)) {
            return bounds;
        }
        let [x0, y0, x1, y1] = self.bounds;
        if !(x0.is_finite() && x1.is_finite()) {
            return bounds;
        }
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        // In pixels: how close to the grid edge a pole counts as on it.
        const EDGE: f64 = 1e-7;
        let mut around = false;
        let mut on_edge = false;
        let mut reached = [false; 2];
        for (lat, reached) in [90.0, -90.0].into_iter().zip(&mut reached) {
            let (px, py) = model.from_lonlat_deg_raw(0.0, lat);
            if !(px.is_finite() && py >= y0 - 1e-9 && py <= y1 + 1e-9) {
                continue;
            }
            // A grid pole on the geographic pole is a whole native row with no longitude of
            // its own: the edge walk alone tells how far round the grid goes.
            if py.abs() >= 90.0 - 1e-6 {
                (*reached, on_edge) = (true, true);
                continue;
            }
            // Only look on the turns the grid spans. The cap bounds the work for absurd
            // longitudes, where adding 360 may not even change the value.
            let first = ((x0 - px - 1e-9) / 360.0).ceil();
            let hit = (0..16)
                .map(|i| px + 360.0 * (first + f64::from(i)))
                .take_while(|&x| x <= x1 + 1e-9)
                .find_map(|x| curv.crs_to_pixel(x, py));
            if let Some((col, row)) = hit {
                *reached = true;
                if col > EDGE && col < w - EDGE && row > EDGE && row < h - EDGE {
                    around = true;
                } else {
                    on_edge = true;
                }
            }
        }
        if around {
            (bounds[0], bounds[2]) = (-180.0, 180.0);
        } else if on_edge {
            // The grid's own walk samples the pole itself and can jump to every longitude.
            let rect = [EDGE, EDGE, w - EDGE, h - EDGE];
            let native = |col, row| curv.pixel_to_crs(col, row);
            if let Some(walked) = cogzilla_proj::wgs84_edge_bounds(model, rect, &native) {
                bounds = walked;
            }
        }
        if reached[0] {
            bounds[3] = 90.0;
        }
        if reached[1] {
            bounds[1] = -90.0;
        }
        bounds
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
                    let (lon, lat) = self.crs.model.to_lonlat_deg_raw(sx, sy);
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
        visit_edge(
            (0..=steps)
                .map(|i| (i as f64 / steps as f64 * w, 0.0))
                .collect(),
        );
        visit_edge(
            (0..=steps)
                .map(|i| (i as f64 / steps as f64 * w, h))
                .collect(),
        );
        visit_edge(
            (0..=steps)
                .map(|i| (0.0, i as f64 / steps as f64 * h))
                .collect(),
        );
        visit_edge(
            (0..=steps)
                .map(|i| (w, i as f64 / steps as f64 * h))
                .collect(),
        );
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
    let dims = crate::select::arrange_dims_in_group(meta, Some(group))?;
    let (h, w) = (
        meta.shape[dims.y_axis] as usize,
        meta.shape[dims.x_axis] as usize,
    );

    if let Some(geo) = try_resolve_spatial_convention_geo(group, meta, &dims, h, w)? {
        return Ok(geo);
    }

    let initial_crs = resolve_crs(group, meta)?;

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
    let y_meta = group
        .array(&y_name)
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("Y coordinate array {y_name:?} not found in group"),
        })?;
    let x_meta = group
        .array(&x_name)
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("X coordinate array {x_name:?} not found in group"),
        })?;

    if y_meta.rank() == 1 && x_meta.rank() == 1 {
        let (y_vals, x_vals) = futures_util::future::try_join(
            read_coord_1d_with_caps(store, &group.child_prefix(&y_name), y_meta, caps),
            read_coord_1d_with_caps(store, &group.child_prefix(&x_name), x_meta, caps),
        )
        .await?;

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
            AxisCoordinates {
                name: x_name,
                centers: &x_vals,
                dtype: x_meta.dtype,
                bounds: x_bounds,
            },
            AxisCoordinates {
                name: y_name,
                centers: &y_vals,
                dtype: y_meta.dtype,
                bounds: y_bounds,
            },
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
            &x_name, &y_name, w as u32, h as u32, xs, ys, is_geo,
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

/// Derive a regular affine [`ZarrGeo`] directly from GeoZarr `spatial:` convention attributes
/// (`spatial:transform`, `spatial:transform_type`, `spatial:dimensions`, `spatial:shape`,
/// `spatial:registration`) without downloading 1-D coordinate arrays.
fn try_resolve_spatial_convention_geo(
    group: &GroupView<'_>,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    h: usize,
    w: usize,
) -> Result<Option<ZarrGeo>, ZarrError> {
    use serde_json::Value;

    if w == 0 || h == 0 {
        return Ok(None);
    }
    let (Ok(width), Ok(height)) = (u32::try_from(w), u32::try_from(h)) else {
        return Ok(None);
    };
    let (attrs, from_group) = if meta.attributes.contains_key("spatial:transform") {
        (&meta.attributes, false)
    } else if group.attributes().contains_key("spatial:transform") {
        (group.attributes(), true)
    } else {
        return Ok(None);
    };
    // If the transform came from the enclosing group, do not mix it with a variable-level CRS
    // override (which may use different units) or apply it to an array without a matching shape.
    if from_group {
        const VAR_CRS_KEYS: &[&str] = &[
            "grid_mapping",
            "proj:code",
            "proj:wkt2",
            "proj:projjson",
            "spatial:crs",
            "crs",
        ];
        if VAR_CRS_KEYS
            .iter()
            .any(|k| meta.attributes.contains_key(*k))
            || !attrs.contains_key("spatial:shape")
        {
            return Ok(None);
        }
    }
    // If the variable explicitly declares `coordinates` pointing to a 2-D auxiliary grid,
    // defer to coordinate-array discovery rather than assuming an axis-aligned affine grid.
    if collect_coord_attr_names(meta)
        .iter()
        .any(|name| group.array(name).is_some_and(|cm| cm.rank() >= 2))
    {
        return Ok(None);
    }
    if let Some(tt_val) = attrs.get("spatial:transform_type") {
        let Some(tt) = tt_val.as_str() else {
            return Ok(None);
        };
        if tt != "affine" {
            return Ok(None);
        }
    }
    let Some(t_arr) = attrs.get("spatial:transform").and_then(Value::as_array) else {
        return Ok(None);
    };
    if t_arr.len() != 6 {
        return Ok(None);
    }
    let Some([a, b, c, d, e, f]) = t_arr
        .iter()
        .map(Value::as_f64)
        .collect::<Option<Vec<f64>>>()
        .and_then(|v| <[f64; 6]>::try_from(v).ok())
    else {
        return Ok(None);
    };
    if !(a.is_finite() && b == 0.0 && c.is_finite() && d == 0.0 && e.is_finite() && f.is_finite())
        || a == 0.0
        || e == 0.0
    {
        return Ok(None);
    }
    if let Some(sh_val) = attrs.get("spatial:shape") {
        let Some(sh) = sh_val.as_array() else {
            return Ok(None);
        };
        if sh.len() != 2 || sh[0].as_u64() != Some(h as u64) || sh[1].as_u64() != Some(w as u64) {
            return Ok(None);
        }
    }
    let (y_name, x_name) = if let Some(sd_val) = attrs.get("spatial:dimensions") {
        let Some(sd) = sd_val.as_array() else {
            return Ok(None);
        };
        if sd.len() != 2 {
            return Ok(None);
        }
        let (Some(sy), Some(sx)) = (sd[0].as_str(), sd[1].as_str()) else {
            return Ok(None);
        };
        if dims.y_name.as_deref().is_some_and(|n| n != sy)
            || dims.x_name.as_deref().is_some_and(|n| n != sx)
        {
            return Ok(None);
        }
        (sy.to_string(), sx.to_string())
    } else {
        (
            dims.y_name.clone().unwrap_or_else(|| "y".to_string()),
            dims.x_name.clone().unwrap_or_else(|| "x".to_string()),
        )
    };
    for (coord_name, expected_len) in [(&x_name, w as u64), (&y_name, h as u64)] {
        if let Some(cm) = group.array(coord_name)
            && (cm.rank() != 1
                || cm.shape.first().copied() != Some(expected_len)
                || cm.attributes.contains_key("bounds"))
        {
            return Ok(None);
        }
    }
    let (mut x_origin, y_origin) = match attrs.get("spatial:registration") {
        None => (c, f),
        Some(v) => match v.as_str() {
            Some("pixel") => (c, f),
            Some("node") => (c - 0.5 * a, f - 0.5 * e),
            _ => return Ok(None),
        },
    };
    let x_units = group
        .array(&x_name)
        .and_then(|arr| arr.attributes.get("units"))
        .and_then(Value::as_str);
    let y_units = group
        .array(&y_name)
        .and_then(|arr| arr.attributes.get("units"))
        .and_then(Value::as_str);
    let (crs, crs_defaulted) = resolve_crs_with_units_inner(group, meta, x_units, y_units)?;

    let x_first = x_origin + 0.5 * a;
    let x_last = x_origin + (w as f64 - 0.5) * a;
    let y_first = y_origin + 0.5 * e;
    let y_last = y_origin + (h as f64 - 0.5) * e;
    if crs_defaulted {
        validate_defaulted_geographic_coords(&[x_first, x_last], &[y_first, y_last])?;
    }

    let mut lon_0_360 = false;
    let mut lon_wrap_shift = 0u32;
    match zero_to_360_axis(&crs.model, x_first, x_last, a.abs()) {
        Some(ZeroTo360::Past180) => {
            lon_0_360 = true;
            if let Some(norm_first) = normalize_geographic_lon(x_first) {
                x_origin = norm_first - 0.5 * a;
            }
        }
        Some(ZeroTo360::Crosses180) => {
            lon_0_360 = true;
            if a > 0.0 {
                let mut split = ((180.0 - x_first) / a).ceil().max(0.0) as u32;
                while split > 0 && x_first + (split - 1) as f64 * a >= 180.0 {
                    split -= 1;
                }
                while split < width && x_first + split as f64 * a < 180.0 {
                    split += 1;
                }
                if split < width {
                    lon_wrap_shift = split;
                }
            }
        }
        None => {}
    }

    let affine = Affine2D {
        a,
        b: 0.0,
        c: x_origin,
        d: 0.0,
        e,
        f: y_origin,
    };
    let bounds = if lon_0_360 && lon_wrap_shift > 0 && crs.model.is_wgs84_degrees() {
        crs.model
            .wgs84_bounds(&affine, None, width, height)
            .to_unwrapped_bounds()
            .to_array()
    } else {
        let (x0, y0) = affine.forward(0.0, 0.0);
        let (x1, y1) = affine.forward(w as f64, h as f64);
        [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
    };

    Ok(Some(ZarrGeo {
        crs,
        grid: ZarrGrid::Regular(affine),
        width,
        height,
        bounds,
        x_dim: x_name,
        y_dim: y_name,
        lon_0_360,
        lon_wrap_shift,
    }))
}

/// Where a `0..360` longitude axis lies relative to the antimeridian.
enum ZeroTo360 {
    /// Every center is at or past 180.
    Past180,
    /// The axis starts before 180 and ends past it.
    Crosses180,
}

/// Classify an axis from its first and last centers, or `None` when it is not a `0..360`
/// longitude axis. `end_step` is the center spacing at the ends of the axis.
fn zero_to_360_axis(model: &CrsModel, first: f64, last: f64, end_step: f64) -> Option<ZeroTo360> {
    if !has_longitude_x(model) {
        return None;
    }
    let x_min = first.min(last);
    let x_max = first.max(last);
    let max_allowed = if matches!(model.projection(), Projection::RotatedPole(_)) {
        540.0
    } else {
        360.0 + end_step
    };
    if !(x_min >= -1e-6 && x_max > 180.0 && x_max <= max_allowed) {
        return None;
    }
    Some(if x_min >= 180.0 - 1e-6 {
        ZeroTo360::Past180
    } else {
        ZeroTo360::Crosses180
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
    let axis = |name, centers| AxisCoordinates {
        name,
        centers,
        dtype: SampleType::Float64,
        bounds: None,
    };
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
            Some((bounds, bounds_dtype)) => {
                axis.with_bounds_with_dtype(&self.name, bounds, *bounds_dtype)
            }
            None => Ok(axis),
        }
    }
}

fn derive_1d_geo(
    crs: ZarrCrs,
    x: AxisCoordinates<'_>,
    y: AxisCoordinates<'_>,
) -> Result<ZarrGeo, ZarrError> {
    if let (Some(dx), Some(dy)) = (x.affine_step(), y.affine_step()) {
        let (x_vals, y_vals) = (x.centers, y.centers);
        let w = x_vals.len() as f64;
        let h = y_vals.len() as f64;
        let mut x_origin = x_vals[0] - 0.5 * dx;
        let y_origin = y_vals[0] - 0.5 * dy;

        let mut lon_0_360 = false;
        let mut lon_wrap_shift = 0u32;
        match zero_to_360_axis(&crs.model, x_vals[0], x_vals[x_vals.len() - 1], dx.abs()) {
            Some(ZeroTo360::Past180) => {
                lon_0_360 = true;
                if let Some(norm_first) = normalize_geographic_lon(x_vals[0]) {
                    x_origin = norm_first - 0.5 * dx;
                }
            }
            Some(ZeroTo360::Crosses180) => {
                lon_0_360 = true;
                if dx > 0.0
                    && let Some(split) = x_vals.iter().position(|&lon| lon >= 180.0)
                {
                    lon_wrap_shift = split as u32;
                }
            }
            None => {}
        }

        let affine = Affine2D {
            a: dx,
            b: 0.0,
            c: x_origin,
            d: 0.0,
            e: dy,
            f: y_origin,
        };

        let bounds = if lon_0_360 && lon_wrap_shift > 0 && crs.model.is_wgs84_degrees() {
            crs.model
                .wgs84_bounds(&affine, None, x_vals.len() as u32, y_vals.len() as u32)
                .to_unwrapped_bounds()
                .to_array()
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
    let centers = &x_axis.centers;
    let last = centers.len() - 1;
    let end_step = (centers[1] - centers[0])
        .abs()
        .max((centers[last] - centers[last - 1]).abs());
    match zero_to_360_axis(&crs.model, centers[0], centers[last], end_step) {
        Some(ZeroTo360::Past180) => {
            lon_0_360 = true;
            x_axis.shift(-360.0);
        }
        Some(ZeroTo360::Crosses180) => {
            lon_0_360 = true;
            if x_axis.ascending
                && let Some(split) = centers.iter().position(|&lon| lon >= 180.0)
            {
                lon_wrap_shift = split as u32;
            }
        }
        None => {}
    }
    if has_longitude_x(&crs.model) {
        x_axis.close_longitude_seam();
    }

    let bounds = if crs.model.is_wgs84_degrees() && x_axis.max_val - x_axis.min_val >= 360.0 - 1e-6
    {
        [-180.0, y_axis.min_val, 180.0, y_axis.max_val]
    } else {
        [
            x_axis.min_val,
            y_axis.min_val,
            x_axis.max_val,
            y_axis.max_val,
        ]
    };
    let width = x_axis.centers.len() as u32;
    let height = y_axis.centers.len() as u32;

    Ok(ZarrGeo {
        crs,
        grid: ZarrGrid::Rectilinear1D(RectilinearGrid {
            x: x_axis,
            y: y_axis,
        }),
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
    let name = attr.as_str().ok_or_else(|| ZarrError::InvalidSelection {
        detail: "bounds attribute must name an array".into(),
    })?;
    let bounds = group
        .array(name)
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("missing bounds array {name:?}"),
        })?;
    if bounds.shape != [meta.shape[0], 2] {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "expected {name} bounds shape [{}, 2], got {:?}",
                meta.shape[0], bounds.shape
            ),
        });
    }
    let bytes = usize::try_from(meta.shape[0])
        .unwrap_or(usize::MAX)
        .saturating_mul(16);
    if bytes > caps.max_curvilinear_coord_bytes {
        return Err(ZarrError::CapExceeded {
            kind: "coordinate bounds bytes",
            computed: bytes,
            cap: caps.max_curvilinear_coord_bytes,
        });
    }
    // CF bounds use (coordinate, vertex), including when the coordinate is X.
    let dims = ArrangedDims {
        rank: 2,
        y_axis: 0,
        x_axis: 1,
        y_name: None,
        x_name: None,
        non_spatial: vec![],
    };
    let values =
        read_coord_2d_with_dims(store, &group.child_prefix(name), bounds, &dims, caps).await?;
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
    validate_axis_values(dim, vals)?;
    let step = if matches!(dtype, SampleType::Float32) {
        (vals[vals.len() - 1] - vals[0]) / (vals.len() - 1) as f64
    } else {
        vals[1] - vals[0]
    };
    if !step.is_finite() || step == 0.0 {
        return Err(ZarrError::IrregularGrid {
            dim: dim.to_string(),
            index: 1,
            detail: format!(
                "zero or invalid initial spacing ({} -> {})",
                vals[0], vals[1]
            ),
        });
    }
    let max_abs = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let base_tol = step.abs() * 1e-4;
    let ulp_tol = if matches!(dtype, SampleType::Float32) {
        (f32::EPSILON as f64) * max_abs.max(1.0) * 4.0
    } else {
        f64::EPSILON * max_abs.max(1.0) * 64.0
    };
    // Never allow quantization tolerance to exceed 1% of a cell, or genuinely
    // non-uniform tight-spacing grids get misclassified as affine (#3092).
    let tol = base_tol.max(ulp_tol).min(step.abs() * 1e-2);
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
    let chunk_u64 = sharding
        .as_ref()
        .map_or(meta.chunk_shape[0], |cfg| cfg.inner_chunk_shape[0]);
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
            crate::StringDtype::VlenUtf8 => std::mem::size_of::<String>()
                .saturating_add(meta.storage_fill_string().map_or(0, str::len)),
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
            if prefix.is_empty() {
                key
            } else {
                format!("{prefix}/{key}")
            }
        })
        .collect();
    let batch_size =
        crate::virtual_store::chunk_batch_size(16, c.saturating_mul(meta.dtype.bytes_per_sample()));
    let inner_meta = sharding
        .as_ref()
        .filter(|_| meta.is_string())
        .map(|cfg| ArrayMeta {
            chunk_shape: cfg.inner_chunk_shape.clone(),
            codecs: cfg.inner_codecs.clone(),
            ..meta.clone()
        });
    let decode_meta = inner_meta.as_ref().unwrap_or(meta);
    let index_cache = crate::ShardIndexCache::new();
    let mut revisions = rustc_hash::FxHashMap::default();
    for (batch, keys) in keys.chunks(batch_size).enumerate() {
        let start = batch * batch_size;
        let payloads = if let Some(cfg) = &sharding {
            let indices = (start..start + keys.len())
                .map(|i| vec![i as u64])
                .collect::<Vec<_>>();
            let (raw, observed) = crate::sharding::fetch_sharded_raw_batch_with_meta(
                store,
                prefix,
                meta,
                cfg,
                &index_cache,
                &indices,
                16,
            )
            .await?;
            crate::sharding::check_batch_revisions(&mut revisions, &observed)?;
            raw.into_iter().map(|r| r.map(|(bytes, _)| bytes)).collect()
        } else {
            crate::virtual_store::fetch_chunk_payloads(
                store,
                keys,
                meta.can_fill_missing_chunk(),
                16,
            )
            .await?
        };
        for (i, (key, raw)) in keys.iter().zip(payloads).enumerate() {
            let ci = start + i;
            let count = (len - ci * c).min(c);
            if let CoordValues::String(strings) = &mut out {
                if let Some(raw) = raw {
                    strings.extend(decode_string_chunk(decode_meta, &raw, key, count)?);
                } else {
                    let label =
                        meta.storage_fill_string()
                            .ok_or_else(|| ZarrError::MissingChunk {
                                chunk_key: key.clone(),
                            })?;
                    strings.resize_with(strings.len() + count, || label.to_owned());
                }
                continue;
            }
            let bytes = match raw {
                Some(raw) => {
                    crate::reader::decode_nd_chunk_raw(meta, sharding.as_ref(), &raw, key)?
                }
                None => {
                    let (sample, width) = crate::reader::encode_storage_fill_sample_bytes(
                        meta, meta.dtype,
                    )
                    .ok_or(ZarrError::MissingChunk {
                        chunk_key: key.clone(),
                    })?;
                    sample[..width].repeat(count)
                }
            };
            match &mut out {
                CoordValues::Int64(v) => v.extend(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .take(count)
                        .map(|&b| i64::from_ne_bytes(b)),
                ),
                CoordValues::Uint64(v) => v.extend(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .take(count)
                        .map(|&b| u64::from_ne_bytes(b)),
                ),
                CoordValues::Numeric(v) => append_native_as_f64(&bytes, meta.dtype, count, v),
                _ => unreachable!(),
            }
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

fn decode_coord_cf(
    meta: &ArrayMeta,
    mut out: CoordValues,
    caps: &ZarrCaps,
) -> Result<CoordValues, ZarrError> {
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
                    _ => unreachable!(
                        "numeric coordinate buffer contains only narrow integers or reals"
                    ),
                };
                if !valid {
                    *v = f64::NAN;
                } else if let Some(p) = packing {
                    *v = if matches!(
                        meta.dtype,
                        SampleType::Float16 | SampleType::Float32 | SampleType::Float64
                    ) {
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
        let values = values
            .into_iter()
            .zip(valid)
            .map(|(n, ok)| if ok { p.unpack_int(n.into()) } else { f64::NAN })
            .collect();
        return Ok(CoordValues::Numeric(values));
    }
    if valid.iter().all(|&ok| ok) {
        return Ok(native(values));
    }
    let mut masked = coord_buffer(values.len(), caps)?;
    masked.extend(
        values
            .into_iter()
            .zip(valid)
            .map(|(n, ok)| ok.then(|| n.into())),
    );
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
        v => v
            .to_f64_vec()
            .ok_or_else(|| ZarrError::UnsupportedSampleType(meta.dtype_label())),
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
        u32::try_from(meta.shape[axis]).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("coordinate axis {axis} exceeds u32"),
        })
    };
    let window =
        cogzilla_raster::PixelWindow::new(0..extent(dims.x_axis)?, 0..extent(dims.y_axis)?)
            .ok_or_else(|| ZarrError::InvalidSelection {
                detail: "empty coordinate plane".into(),
            })?;
    let data = read_window_data(store, array_prefix, meta, dims, &[], caps, &window).await?;
    let valid = cf_validity(meta, &data);
    Ok(scale_window_to_f64(
        &data,
        &valid,
        CfPacking::from_meta(meta).unwrap_or(CfPacking::IDENTITY),
    ))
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
            detail: format!(
                "expected 2D coordinate array, got rank {}",
                coord_meta.rank()
            ),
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
    let dn = coord_meta
        .dimension_names
        .clone()
        .unwrap_or_else(|| vec![None, None]);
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
        SampleType::Float32 => {
            push_native_chunks::<4>(bytes, count, out, |c| f32::from_ne_bytes(c) as f64)
        }
        SampleType::Int64 => {
            push_native_chunks::<8>(bytes, count, out, |c| i64::from_ne_bytes(c) as f64)
        }
        SampleType::Uint64 => {
            push_native_chunks::<8>(bytes, count, out, |c| u64::from_ne_bytes(c) as f64)
        }
        SampleType::Int32 => {
            push_native_chunks::<4>(bytes, count, out, |c| i32::from_ne_bytes(c) as f64)
        }
        SampleType::Uint32 => {
            push_native_chunks::<4>(bytes, count, out, |c| u32::from_ne_bytes(c) as f64)
        }
        SampleType::Int16 => {
            push_native_chunks::<2>(bytes, count, out, |c| i16::from_ne_bytes(c) as f64)
        }
        SampleType::Uint16 => {
            push_native_chunks::<2>(bytes, count, out, |c| u16::from_ne_bytes(c) as f64)
        }
        SampleType::Int8 => out.extend(bytes[..count].iter().map(|&b| (b as i8) as f64)),
        SampleType::Uint8 | SampleType::Bool => {
            out.extend(bytes[..count].iter().map(|&b| b as f64))
        }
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
pub(crate) enum SpatialAxisRole {
    X,
    Y,
}

fn non_horizontal_coord(arr: &ArrayMeta) -> bool {
    let attr = |key: &str| arr.attributes.get(key).and_then(Value::as_str);
    matches!(attr("axis"), Some("Z" | "T"))
        || matches!(
            attr("standard_name"),
            Some("height" | "altitude" | "depth" | "elevation" | "time")
        )
        || matches!(attr("positive"), Some("up" | "down"))
}

pub(crate) fn cf_coord_role(arr: &ArrayMeta) -> Option<SpatialAxisRole> {
    if non_horizontal_coord(arr) {
        return None;
    }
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
    None
}

fn classify_coord_role(name: &str, arr: &ArrayMeta) -> Option<SpatialAxisRole> {
    if let Some(role) = cf_coord_role(arr) {
        return Some(role);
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

/// Names listed by a CF `coordinates` attribute, written as a string or as a JSON array.
pub(crate) fn collect_coord_attr_names(meta: &ArrayMeta) -> Vec<String> {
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

#[derive(Default)]
struct CoordPair {
    x: Option<String>,
    y: Option<String>,
}

impl CoordPair {
    fn record(&mut self, role: SpatialAxisRole, name: &str) {
        let slot = match role {
            SpatialAxisRole::X => &mut self.x,
            SpatialAxisRole::Y => &mut self.y,
        };
        slot.get_or_insert_with(|| name.to_owned());
    }

    fn into_yx(self) -> Option<(String, String)> {
        self.y.zip(self.x)
    }
}

fn fallback_coord_pair(
    group: &GroupView<'_>,
    matches: impl Fn(&ArrayMeta) -> bool,
) -> Option<(String, String)> {
    let find = |names: &[&str]| {
        names
            .iter()
            .find(|&&n| group.array(n).is_some_and(&matches))
            .map(|&n| n.to_owned())
    };
    Some((find(Y_NAMES)?, find(X_NAMES)?))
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
    let mut attr_2d = CoordPair::default();
    let mut attr_1d = CoordPair::default();

    for name in &coord_refs {
        let Some(arr) = group.array(name) else {
            continue;
        };
        if non_horizontal_coord(arr) {
            continue;
        }
        let role = classify_coord_role(name, arr);
        let spans_spatial_dims = arr.dimension_names.as_ref().is_some_and(|ad| {
            ad.iter().flatten().any(|d| {
                dims.x_name.as_deref() == Some(d.as_str())
                    || dims.y_name.as_deref() == Some(d.as_str())
            })
        });
        if arr.rank() >= 3
            && (role.is_some() || spans_spatial_dims || arr.dimension_names.is_none())
        {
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
                Some(role) => attr_2d.record(role, name),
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
        } else if arr.rank() == 1
            && let Some(role) = role
        {
            attr_1d.record(role, name);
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

    match (attr_2d.y, attr_2d.x) {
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

    if let Some(pair) = attr_1d.into_yx() {
        return Ok(pair);
    }

    // 2. Spatial dimension names on the array itself (supports canonical and non-canonical axis orders).
    if let Some(pair_1d) = dim_1d_pair {
        return Ok(pair_1d);
    }

    // 3. CF `axis` ("X"/"Y") or `standard_name` attributes on 1-D arrays in the group.
    let mut found_1d = CoordPair::default();
    let mut found_2d = CoordPair::default();
    for (name, arr) in group.arrays() {
        let Some(role) = cf_coord_role(arr) else {
            continue;
        };
        let pair = if arr.rank() == 1 {
            &mut found_1d
        } else if coord_matches_spatial_shape(arr, h, w) {
            &mut found_2d
        } else {
            continue;
        };
        pair.record(role, &name);
    }
    if let Some(pair) = found_1d.into_yx().or_else(|| found_2d.into_yx()) {
        return Ok(pair);
    }

    // 4. Fallback to TiTiler's standard coordinate name lists (1-D first, then 2-D matching shape).
    if let Some(pair) = fallback_coord_pair(group, |a| a.rank() == 1)
        .or_else(|| fallback_coord_pair(group, |a| coord_matches_spatial_shape(a, h, w)))
    {
        return Ok(pair);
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
mod tests;
