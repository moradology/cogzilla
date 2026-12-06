//! Exact analytical (`exactextract`-style) sub-pixel coverage rasterizer,
//! ellipsoidal area models, and geodesic ring densification.

use std::cell::RefCell;
use std::ops::Range;

use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;

use crate::ZonalError;
use crate::polygon::PolygonMask;

/// WGS84 ellipsoid constants.
const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
const WGS84_B2: f64 = WGS84_A * WGS84_A * (1.0 - WGS84_E2);

/// Reusable thread-local scratch buffers so repeated zonal statistics calls avoid re-allocating.
struct ZonalScratch {
    area: Vec<f64>,
    run_delta: Vec<f64>,
    t_breaks: Vec<f64>,
}

impl ZonalScratch {
    fn new() -> Self {
        Self {
            area: Vec::new(),
            run_delta: Vec::new(),
            t_breaks: Vec::with_capacity(64),
        }
    }
}

thread_local! {
    static ZONAL_SCRATCH: RefCell<ZonalScratch> = RefCell::new(ZonalScratch::new());
}

/// WGS84 authalic zone integral `q(phi)` where `phi` is geodetic latitude in radians.
/// The ellipsoidal surface area between longitudes `[lam0, lam1]` and latitudes `[phi0, phi1]` is:
/// `A = (b^2 / 2) * |lam1 - lam0| * |q(phi1) - q(phi0)|`.
#[inline]
pub fn wgs84_authalic_q(phi_rad: f64) -> f64 {
    let e = WGS84_E2.sqrt();
    let s = phi_rad.sin();
    let es = e * s;
    s / (1.0 - es * es) + es.atanh() / e
}

/// Exact WGS84 ellipsoidal area (m²) of a geographic cell `[lon0, lon1] × [lat0, lat1]` in degrees.
#[inline]
pub fn wgs84_geographic_cell_area_m2(lon0_deg: f64, lon1_deg: f64, lat0_deg: f64, lat1_deg: f64) -> f64 {
    let dlam = (lon1_deg - lon0_deg).abs().to_radians();
    let phi0 = lat0_deg.clamp(-90.0, 90.0).to_radians();
    let phi1 = lat1_deg.clamp(-90.0, 90.0).to_radians();
    0.5 * WGS84_B2 * dlam * (wgs84_authalic_q(phi1) - wgs84_authalic_q(phi0)).abs()
}

/// Minimum per-pixel weight to accumulate into weighted sums (`count`, `sum`, `area`, `mean`).
pub const COV_EPS: f64 = 1e-12;

/// Minimum per-pixel weight for pixel-set statistics (`valid_pixels`, `masked_pixels`,
/// `valid_percent`, `min`, `max`, `unique`, `majority`, `minority`, categorical keys) so
/// `1e-9..1e-8 px²` CRS round-trip residue on aligned boundaries never admits neighbor pixels.
pub const PIXEL_SET_EPS: f64 = 1e-6;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZonalGeomKind {
    Polygon,
    Line,
    Point,
}

/// Local WGS84 meridional radius `R_M`, prime-vertical radius `R_N`, and `|cos(phi)|` at `lat_deg`.
#[inline]
pub fn wgs84_radii_and_cos(lat_deg: f64) -> (f64, f64, f64) {
    let phi = lat_deg.clamp(-89.9999, 89.9999).to_radians();
    let s = phi.sin();
    let denom = 1.0 - WGS84_E2 * s * s;
    let sqrt_d = denom.sqrt();
    let rm = WGS84_A * (1.0 - WGS84_E2) / (denom * sqrt_d);
    let rn = WGS84_A / sqrt_d;
    (rm, rn, phi.cos().abs())
}

/// WGS84 inverse-geodesic distance in metres between two `(lon, lat)` degree coordinates.
///
/// Returns [`ZonalError::InvalidGeometry`] when any endpoint coordinate or resulting length is
/// non-finite.
#[inline]
pub fn wgs84_lonlat_segment_length_m(
    lo0: f64,
    la0: f64,
    lo1: f64,
    la1: f64,
) -> Result<f64, ZonalError> {
    if !(lo0.is_finite() && la0.is_finite() && lo1.is_finite() && la1.is_finite()) {
        return Err(ZonalError::InvalidGeometry(
            "non-finite cell-edge coordinate while measuring physical line length".into(),
        ));
    }
    if la0.abs() > 90.0 || la1.abs() > 90.0 {
        return Err(ZonalError::InvalidGeometry("latitude outside [-90, 90]".into()));
    }
    let len = cogzilla_proj::geodesic_inverse(lo0, la0, lo1, la1).distance_m;
    if !len.is_finite() {
        return Err(ZonalError::InvalidGeometry(
            "non-finite physical line segment length".into(),
        ));
    }
    Ok(len)
}

#[inline]
pub fn snap_near_int(v: f64) -> f64 {
    let r = v.round();
    if (v - r).abs() < 1e-6 { r } else { v }
}

/// Local WGS84 ellipsoidal ground area (m²) of 1 pixel centered at `(col + 0.5, row + 0.5)` via
/// central finite-difference Jacobian of `(col, row) -> (lon, lat)` and WGS84 principal radii of
/// curvature `R_M * R_N * cos(phi)`.
fn wgs84_projected_pixel_area_m2(crs: &CrsModel, p2c: &Affine2D, col: f64, row: f64) -> f64 {
    const EPS: f64 = 1e-3;
    let cx = col + 0.5;
    let cy = row + 0.5;
    let (sxc, syc) = p2c.forward(cx, cy);
    let (_, lac) = crs.to_lonlat_deg(sxc, syc);
    let (sxm, sym) = p2c.forward(cx - EPS, cy);
    let (sxp, syp) = p2c.forward(cx + EPS, cy);
    let (sxn, syn) = p2c.forward(cx, cy - EPS);
    let (sxs, sys) = p2c.forward(cx, cy + EPS);
    let (lom, lam) = crs.to_lonlat_deg(sxm, sym);
    let (lop, lap) = crs.to_lonlat_deg(sxp, syp);
    let (lon, lan) = crs.to_lonlat_deg(sxn, syn);
    let (los, las) = crs.to_lonlat_deg(sxs, sys);
    if !(lac.is_finite()
        && lom.is_finite()
        && lam.is_finite()
        && lop.is_finite()
        && lap.is_finite()
        && lon.is_finite()
        && lan.is_finite()
        && los.is_finite()
        && las.is_finite())
    {
        return 0.0;
    }
    let wrap_dlon = |d: f64| -> f64 {
        if d > 180.0 {
            d - 360.0
        } else if d < -180.0 {
            d + 360.0
        } else {
            d
        }
    };
    let inv_2eps = 0.5 / EPS;
    let dlo_dc = wrap_dlon(lop - lom).to_radians() * inv_2eps;
    let dla_dc = (lap - lam).to_radians() * inv_2eps;
    let dlo_dr = wrap_dlon(los - lon).to_radians() * inv_2eps;
    let dla_dr = (las - lan).to_radians() * inv_2eps;
    let det = (dlo_dc * dla_dr - dlo_dr * dla_dc).abs();
    let (rm, rn, cos_phi) = wgs84_radii_and_cos(lac);
    det * rm * rn * cos_phi
}

/// Ellipsoidal pixel ground-area model over a native pixel window `[c0..c0+win_w) × [r0..r0+win_h)`.
#[derive(Debug, Clone)]
pub enum PixelAreaModel {
    /// Constant area per pixel (variation `< 1e-6` across the window, e.g. small UTM polygon).
    /// Allows skipping per-pixel area weighting in mean/std/quantiles (zero overhead).
    Constant(f64),
    /// Per-row exact area (m²) for Geographic and Web Mercator rasters (`O(win_h)`).
    PerRow(Vec<f64>),
    /// Separable `col_widths[dx] * row_factors[dy]` exact area (m²) for non-uniform 1D geographic grids (`O(win_w + win_h)`).
    Separable {
        col_widths: Vec<f64>,
        row_factors: Vec<f64>,
    },
    /// Per-cell exact WGS84 ellipsoidal quad area (m²) for curvilinear / general non-affine grids.
    PerCell {
        vals: Vec<f64>,
        win_w: usize,
    },
    /// Ground area of the clipped polygon in each cell, already integrated over its coverage.
    Covered { vals: Vec<f64>, win_w: usize },
    /// Coarse `N × N` bilinearly interpolated lattice for large projected polygons.
    Lattice {
        nx: usize,
        ny: usize,
        vals: Vec<f64>,
        win_w: usize,
        win_h: usize,
    },
}

impl PixelAreaModel {
    pub fn build(
        crs: &CrsModel,
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
    ) -> Self {
        if win_w == 0 || win_h == 0 {
            return Self::Constant(0.0);
        }
        // Fast exact O(win_h) closed-form authalic band area for axis-aligned Geographic & EPSG:3857.
        if p2c.is_axis_aligned() {
            if crs.is_geographic() {
                let dlon = p2c.a.abs();
                return Self::build_per_row(win_h, |dy| {
                    let r = (r0 + dy) as f64;
                    let (_, lat0) = p2c.forward(c0 as f64, r);
                    let (_, lat1) = p2c.forward(c0 as f64, r + 1.0);
                    wgs84_geographic_cell_area_m2(0.0, dlon, lat0, lat1)
                });
            }
            if crs.is_web_mercator() {
                let (mx0, _) = p2c.forward(c0 as f64, r0 as f64);
                let (mx1, _) = p2c.forward((c0 + 1) as f64, r0 as f64);
                let (lon0, _) = cogzilla_proj::mercator_to_lonlat_deg(mx0, 0.0);
                let (lon1, _) = cogzilla_proj::mercator_to_lonlat_deg(mx1, 0.0);
                let dlon = (lon1 - lon0).abs();
                return Self::build_per_row(win_h, |dy| {
                    let r = (r0 + dy) as f64;
                    let (_, my0) = p2c.forward(c0 as f64, r);
                    let (_, my1) = p2c.forward(c0 as f64, r + 1.0);
                    let (_, lat0) = cogzilla_proj::mercator_to_lonlat_deg(0.0, my0);
                    let (_, lat1) = cogzilla_proj::mercator_to_lonlat_deg(0.0, my1);
                    wgs84_geographic_cell_area_m2(0.0, dlon, lat0, lat1)
                });
            }
        }

        // Fast exact constant area for WGS84/GRS80 equal-area projections (Albers, LAEA, CEA,
        // Equal Earth, Sinusoidal): every pixel has identical ellipsoidal ground area |det(p2c)| * unit^2.
        let equal_area_ellipsoidal = match crs {
            CrsModel::Albers(p) => p.e2 > 0.0,
            CrsModel::Laea(p) => p.e2 > 0.0,
            CrsModel::CylindricalEqualArea(p) => p.e2 > 0.0,
            CrsModel::EqualEarth(p) => p.e2 > 0.0,
            CrsModel::Sinusoidal(p) => p.e2 > 0.0,
            _ => false,
        };
        if equal_area_ellipsoidal {
            let unit = crs.linear_unit_metres();
            let det = (p2c.a * p2c.e - p2c.b * p2c.d).abs();
            return Self::Constant(det * unit * unit);
        }

        // General projected / rotated CRS: evaluate exact WGS84 Jacobian on a 5×5 lattice of
        // in-bounds pixel centers [c0 .. c0 + win_w - 1] × [r0 .. r0 + win_h - 1].
        let nx = if win_w <= 1 { 1 } else { 5 };
        let ny = if win_h <= 1 { 1 } else { 5 };
        let mut vals = Vec::with_capacity(nx * ny);
        let mut min_a = f64::INFINITY;
        let mut max_a = 0.0_f64;
        let mut sum_a = 0.0_f64;
        let mut valid_nodes = 0usize;
        for iy in 0..ny {
            let fy = if ny == 1 { 0.0 } else { iy as f64 / (ny - 1) as f64 };
            let row = r0 as f64 + fy * ((win_h - 1) as f64);
            for ix in 0..nx {
                let fx = if nx == 1 { 0.0 } else { ix as f64 / (nx - 1) as f64 };
                let col = c0 as f64 + fx * ((win_w - 1) as f64);
                let a = wgs84_projected_pixel_area_m2(crs, p2c, col, row);
                if a > 0.0 {
                    min_a = min_a.min(a);
                    max_a = max_a.max(a);
                    sum_a += a;
                    valid_nodes += 1;
                }
                vals.push(a);
            }
        }
        if valid_nodes == 0 {
            return Self::Constant(0.0);
        }
        let mean_a = sum_a / (valid_nodes as f64);
        for v in &mut vals {
            if *v <= 0.0 {
                *v = mean_a;
            }
        }
        if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
            return Self::Constant(mean_a);
        }
        Self::Lattice {
            nx,
            ny,
            vals,
            win_w,
            win_h,
        }
    }

    fn build_per_row(win_h: usize, mut row_area: impl FnMut(usize) -> f64) -> Self {
        let mut rows = Vec::with_capacity(win_h);
        let mut min_a = f64::INFINITY;
        let mut max_a = 0.0_f64;
        for dy in 0..win_h {
            let a = row_area(dy);
            min_a = min_a.min(a);
            max_a = max_a.max(a);
            rows.push(a);
        }
        if max_a > 0.0 && (max_a - min_a) / max_a < 1e-6 {
            return Self::Constant(0.5 * (min_a + max_a));
        }
        Self::PerRow(rows)
    }

    #[inline(always)]
    pub fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    /// Physical polygon area, using the prepared boundary integral when available.
    #[inline]
    pub fn covered_area_at(&self, dx: usize, dy: usize, coverage: f64) -> f64 {
        let area = self.area_at(dx, dy);
        if matches!(self, Self::Covered { .. }) { area } else { coverage * area }
    }

    /// Area represented at this cell (m²). For a prepared polygon this is its covered area.
    #[inline(always)]
    pub fn area_at(&self, dx: usize, dy: usize) -> f64 {
        match self {
            Self::Constant(a) => *a,
            Self::PerRow(rows) => rows[dy],
            Self::Separable { col_widths, row_factors } => col_widths[dx] * row_factors[dy],
            Self::PerCell { vals, win_w } | Self::Covered { vals, win_w } => vals[dy * win_w + dx],
            Self::Lattice {
                nx,
                ny,
                vals,
                win_w,
                win_h,
            } => {
                let fx = if *nx <= 1 || *win_w <= 1 {
                    0.0
                } else {
                    (dx as f64 / ((*win_w - 1) as f64)).clamp(0.0, 1.0) * ((*nx - 1) as f64)
                };
                let fy = if *ny <= 1 || *win_h <= 1 {
                    0.0
                } else {
                    (dy as f64 / ((*win_h - 1) as f64)).clamp(0.0, 1.0) * ((*ny - 1) as f64)
                };
                let x0 = (fx.floor() as usize).min(nx.saturating_sub(1));
                let x1 = (x0 + 1).min(nx.saturating_sub(1));
                let y0 = (fy.floor() as usize).min(ny.saturating_sub(1));
                let y1 = (y0 + 1).min(ny.saturating_sub(1));
                let tx = fx - x0 as f64;
                let ty = fy - y0 as f64;
                let v00 = vals[y0 * nx + x0];
                let v10 = vals[y0 * nx + x1];
                let v01 = vals[y1 * nx + x0];
                let v11 = vals[y1 * nx + x1];
                let top = v00 + (v10 - v00) * tx;
                let bot = v01 + (v11 - v01) * tx;
                top + (bot - top) * ty
            }
        }
    }
}

pub(crate) fn ring_lon_shifts_tol(ring: &[(f64, f64)], x_span: (f64, f64), eps: f64) -> Vec<f64> {
    if ring.is_empty() {
        return vec![0.0];
    }
    let (x_lo, x_hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    let (mut r_lo, mut r_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(lon, _) in ring {
        if lon.is_finite() {
            r_lo = r_lo.min(lon);
            r_hi = r_hi.max(lon);
        }
    }
    if !r_lo.is_finite() {
        return vec![0.0];
    }
    let mut shifts = Vec::with_capacity(2);
    for shift in [0.0_f64, 360.0, -360.0] {
        let overlaps = if eps > 0.0 {
            r_hi + shift >= x_lo - eps && r_lo + shift <= x_hi + eps
        } else {
            r_lo + shift < x_hi && r_hi + shift > x_lo
        };
        if overlaps {
            shifts.push(shift);
        }
    }
    if shifts.is_empty() {
        shifts.push(0.0);
    }
    shifts
}

/// Compute uniform `360°` longitude shifts (`0.0`, `+360.0`, `-360.0`) for a whole ring so that
/// every overlapping shift intersects a geographic raster's native `[x_lo, x_hi]` longitude span
/// without tearing or inverting rings that cross `0°` or `±180°`.
pub fn ring_lon_shifts(ring: &[(f64, f64)], x_span: (f64, f64)) -> Vec<f64> {
    ring_lon_shifts_tol(ring, x_span, 0.0)
}

/// Compute uniform `360°` longitude shifts (`0.0`, `+360.0`, `-360.0`) for a whole ring against a
/// COG IFD's native longitude span.
pub fn geo_ring_lon_shifts(
    ring: &[(f64, f64)],
    ifd: &cogzilla_tiff::IfdMeta,
    is_geo_dataset: bool,
) -> Vec<f64> {
    if !is_geo_dataset {
        return vec![0.0];
    }
    ring_lon_shifts(ring, affine_lon_span(&ifd.pixel_to_crs, ifd.width as usize, ifd.height as usize))
}

/// Shift a single point's longitude by `±360°` if needed to land inside `[x_lo, x_hi]`.
pub(crate) fn point_lon_shift(lon: f64, x_span: (f64, f64)) -> f64 {
    if !lon.is_finite() {
        return lon;
    }
    let (x_lo, x_hi) = if x_span.0 <= x_span.1 {
        x_span
    } else {
        (x_span.1, x_span.0)
    };
    if lon < x_lo && lon + 360.0 <= x_hi {
        lon + 360.0
    } else if lon > x_hi && lon - 360.0 >= x_lo {
        lon - 360.0
    } else {
        lon
    }
}

/// Shift a single point's longitude by `±360°` if needed to land inside a geographic raster's
/// native `[x_lo, x_hi]` span.
pub fn geo_point_lon_shift(lon: f64, ifd: &cogzilla_tiff::IfdMeta, is_geo_dataset: bool) -> f64 {
    if !is_geo_dataset {
        return lon;
    }
    point_lon_shift(lon, affine_lon_span(&ifd.pixel_to_crs, ifd.width as usize, ifd.height as usize))
}

/// Transform a WGS84 `(lon, lat)` degree coordinate into the dataset CRS while preserving
/// `lon_shift_deg` across datum-shifted geographic CRSs (e.g. NAD27/OSGB36/Amersfoort/CH1903).
#[inline]
pub fn lonlat_to_dataset_crs(
    crs: &CrsModel,
    is_geo_dataset: bool,
    is_wgs84_geo: bool,
    lon_shift_deg: f64,
    lon: f64,
    lat: f64,
) -> (f64, f64) {
    if is_wgs84_geo {
        (lon + lon_shift_deg, lat)
    } else if is_geo_dataset {
        let (gx, gy) = crs.from_lonlat_deg(lon, lat);
        (gx + lon_shift_deg, gy)
    } else {
        crs.from_lonlat_deg(lon + lon_shift_deg, lat)
    }
}

/// Visit vertices and optional intermediate samples of a WGS84 path with at least two points.
/// Set `close_ring` for an open ring to sample its closing edge without repeating the first vertex.
pub fn visit_densified_lonlat(
    ring: &[(f64, f64)],
    densify_lonlat: bool,
    total_vertices_hint: usize,
    close_ring: bool,
    mut visit: impl FnMut(f64, f64),
) {
    if ring.len() < 2 {
        return;
    }
    if !densify_lonlat {
        for &(lo, la) in ring {
            visit(lo, la);
        }
        return;
    }
    let max_step_deg = if total_vertices_hint > 2048 { 0.1 } else { 0.01 };
    for i in 0..ring.len() {
        let (x0, y0) = ring[i];
        visit(x0, y0);
        if i + 1 < ring.len() || close_ring {
            let (x1, y1) = ring[(i + 1) % ring.len()];
            let dist = (x1 - x0).hypot(y1 - y0);
            if dist > max_step_deg {
                let segs = ((dist / max_step_deg).ceil() as usize).clamp(1, 64);
                for k in 1..segs {
                    let t = k as f64 / segs as f64;
                    visit(x0 + t * (x1 - x0), y0 + t * (y1 - y0));
                }
            }
        }
    }
}

/// Densify a ring in WGS84 `(lon, lat)` degrees (when `densify_lonlat` is `true`) and project
/// each vertex to pixel coordinates with `project_lonlat`, snapping near-integer grid coordinates
/// via [`snap_near_int`].
///
/// Tolerance: `0.01°` (~1.1 km) for normal polygons (`<= 2048` vertices), relaxed to `0.1°` for
/// high-vertex polygons (`> 2048` vertices), capped at 64 subdivisions per edge.
/// Vertices where `project_lonlat` returns `None` are emitted as `(f64::NAN, f64::NAN)`.
pub fn densify_ring_lonlat_with(
    ring: &[(f64, f64)],
    densify_lonlat: bool,
    total_vertices_hint: usize,
    project_lonlat: impl Fn(f64, f64) -> Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
    if ring.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ring.len());
    visit_densified_lonlat(ring, densify_lonlat, total_vertices_hint, false, |lon, lat| {
        let (col, row) = project_lonlat(lon, lat).unwrap_or((f64::NAN, f64::NAN));
        // Snap vertices within 1e-6 px of an integer grid line onto it before clipping so
        // CRS round-trip noise (e.g. UTM -> WGS84 -> UTM ~1e-9 px) never bleeds into neighbors.
        out.push((snap_near_int(col), snap_near_int(row)));
    });
    out
}

/// Projection and densification options for [`densify_ring_lonlat_to_pixel`].
#[derive(Debug, Clone, Copy)]
pub struct RingToPixelOpts<'a> {
    pub crs: &'a CrsModel,
    pub crs_to_pixel: &'a Affine2D,
    pub gcp_poly: Option<&'a cogzilla_tiff::GcpPoly>,
    pub is_geo_dataset: bool,
    pub densify_lonlat: bool,
    pub lon_shift_deg: f64,
    pub total_vertices_hint: usize,
}

/// Densify a ring in WGS84 `(lon, lat)` degrees before transforming into a non-geographic dataset CRS,
/// so straight GeoJSON edges do not introduce boundary projection error.
/// Tolerance: `0.01°` (~1.1 km) for normal polygons (`<= 2048` vertices), relaxed to `0.1°` for
/// high-vertex polygons (`> 2048` vertices), capped at 64 subdivisions per edge.
pub fn densify_ring_lonlat_to_pixel(
    ring: &[(f64, f64)],
    opts: &RingToPixelOpts<'_>,
) -> Vec<(f64, f64)> {
    let &RingToPixelOpts {
        crs,
        crs_to_pixel,
        gcp_poly,
        is_geo_dataset,
        densify_lonlat,
        lon_shift_deg,
        total_vertices_hint,
    } = opts;
    let is_wgs84_geo = crs.is_wgs84_degrees();
    densify_ring_lonlat_with(ring, densify_lonlat, total_vertices_hint, |lon, lat| {
        let (sx, sy) =
            lonlat_to_dataset_crs(crs, is_geo_dataset, is_wgs84_geo, lon_shift_deg, lon, lat);
        Some(if let Some(poly) = gcp_poly {
            cogzilla_proj::gcp_crs_to_pixel(poly, sx, sy)
        } else {
            crs_to_pixel.forward(sx, sy)
        })
    })
}

/// Bounding box of the finite points, in `[min_x, min_y, max_x, max_y]` order.
pub fn finite_points_bounds<'a>(
    points: impl IntoIterator<Item = &'a (f64, f64)>,
) -> Option<[f64; 4]> {
    let mut acc = cogzilla_proj::crs::EdgeBoundsAcc::new(f64::INFINITY);
    for &point in points {
        acc.push_point(Some(point));
    }
    acc.is_valid().then(|| acc.bounds())
}

/// Signed planar shoelace area, implicitly closing the ring. Counterclockwise rings are positive.
#[inline]
pub fn ring_signed_area(ring: &[(f64, f64)]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let (ox, oy) = ring[0];
    0.5 * ring[1..].windows(2).map(|edge| {
        let (ax, ay) = edge[0];
        let (bx, by) = edge[1];
        (ax - ox) * (by - oy) - (bx - ox) * (ay - oy)
    }).sum::<f64>()
}

#[derive(Clone, Copy)]
struct EdgeGridWindow {
    c0: i64,
    r0: i64,
    win_w: usize,
    win_h: usize,
}

/// Traverse one directed edge `(x0, y0) -> (x1, y1)` across the pixel grid `[c0..c1) × [r0..r1)`
/// and accumulate exact Green's-theorem per-cell area and scanline run deltas.
fn accumulate_edge_exact(
    (x0, y0): (f64, f64),
    (x1, y1): (f64, f64),
    window: EdgeGridWindow,
    scratch: &mut ZonalScratch,
) {
    let EdgeGridWindow {
        c0,
        r0,
        win_w,
        win_h,
    } = window;
    let ZonalScratch {
        area,
        run_delta,
        t_breaks,
    } = scratch;
    let dy_total = y1 - y0;
    if dy_total == 0.0 || !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let r1 = r0 + win_h as i64;
    let c1 = c0 + win_w as i64;

    // Quick vertical reject if edge is completely outside [r0, r1].
    let y_min = y0.min(y1);
    let y_max = y0.max(y1);
    if y_max <= r0 as f64 || y_min >= r1 as f64 {
        return;
    }

    // Clip segment to y ∈ [r0, r1].
    let mut t_start = 0.0_f64;
    let mut t_end = 1.0_f64;
    if dy_total > 0.0 {
        if y0 < r0 as f64 {
            t_start = t_start.max((r0 as f64 - y0) / dy_total);
        }
        if y1 > r1 as f64 {
            t_end = t_end.min((r1 as f64 - y0) / dy_total);
        }
    } else {
        if y0 > r1 as f64 {
            t_start = t_start.max((r1 as f64 - y0) / dy_total);
        }
        if y1 < r0 as f64 {
            t_end = t_end.min((r0 as f64 - y0) / dy_total);
        }
    }
    if t_end <= t_start {
        return;
    }

    let dx_total = x1 - x0;
    let sx0 = x0 + t_start * dx_total;
    let sy0 = y0 + t_start * dy_total;
    let sx1 = x0 + t_end * dx_total;
    let sy1 = y0 + t_end * dy_total;

    t_breaks.clear();
    t_breaks.push(t_start);
    t_breaks.push(t_end);

    // Collect all horizontal grid-line crossings y = k strictly inside (t_start, t_end).
    let ry_lo = sy0.min(sy1).ceil() as i64;
    let ry_hi = sy0.max(sy1).floor() as i64;
    for ry in ry_lo.max(r0)..=ry_hi.min(r1) {
        let t = (ry as f64 - y0) / dy_total;
        if t > t_start && t < t_end {
            t_breaks.push(t);
        }
    }

    // Collect all vertical grid-line crossings x = k strictly inside (t_start, t_end) and within [c0, c1].
    if dx_total != 0.0 {
        let cx_lo = sx0.min(sx1).ceil() as i64;
        let cx_hi = sx0.max(sx1).floor() as i64;
        for cx in cx_lo.max(c0)..=cx_hi.min(c1) {
            let t = (cx as f64 - x0) / dx_total;
            if t > t_start && t < t_end {
                t_breaks.push(t);
            }
        }
    }

    t_breaks.sort_unstable_by(|a, b| a.total_cmp(b));

    let stride_delta = win_w + 1;
    for k in 0..t_breaks.len() - 1 {
        let ta = t_breaks[k];
        let tb = t_breaks[k + 1];
        if tb - ta <= 1e-15 {
            continue;
        }
        let ax = x0 + ta * dx_total;
        let ay = y0 + ta * dy_total;
        let bx = x0 + tb * dx_total;
        let by = y0 + tb * dy_total;
        let seg_dy = by - ay;
        if seg_dy == 0.0 {
            continue;
        }
        let mid_y = 0.5 * (ay + by);
        let r = mid_y.floor() as i64;
        if r < r0 || r >= r1 {
            continue;
        }
        let row_idx = (r - r0) as usize;
        let mid_x = 0.5 * (ax + bx);
        let c = mid_x.floor() as i64;
        if c < c0 {
            // Segment lies strictly to the left of the window: contributes -seg_dy to every cell in this row.
            run_delta[row_idx * stride_delta] += -seg_dy;
        } else if c < c1 {
            let col_idx = (c - c0) as usize;
            area[row_idx * win_w + col_idx] += (mid_x - (c as f64 + 1.0)) * seg_dy;
            run_delta[row_idx * stride_delta + col_idx + 1] += -seg_dy;
        }
        // If c >= c1, segment lies strictly to the right of the window: zero contribution to [c0, c1).
    }
}

/// Rasterize exact analytical coverage fractions `∈ [0.0, 1.0]` for a collection of polygons
/// (each polygon = `[outer_ring, hole1, ...]`, coordinates in native pixel space), optional
/// polylines (weighted by clipped segment length per cell, clamped to `1.0`), and optional
/// points (weight `1.0` at the containing pixel) over window `[c0..c0+win_w) × [r0..r0+win_h)`.
pub fn rasterize_exact_coverage(
    polygons_px: &[Vec<Vec<(f64, f64)>>],
    lines_px: &[Vec<(f64, f64)>],
    points_px: &[(f64, f64)],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Vec<f64> {
    let n_px = win_w * win_h;
    let mut cov = vec![0.0_f64; n_px];
    if n_px == 0 {
        return cov;
    }
    let c0_i = c0 as i64;
    let r0_i = r0 as i64;
    let stride_delta = win_w + 1;

    ZONAL_SCRATCH.with(|cell| {
        let mut st = cell.borrow_mut();
        st.area.resize(n_px, 0.0);
        st.run_delta.resize(win_h * stride_delta, 0.0);

        for poly in polygons_px {
            st.area[..n_px].fill(0.0);
            st.run_delta[..win_h * stride_delta].fill(0.0);

            for (ring_idx, ring) in poly.iter().enumerate() {
                if ring.len() < 3 {
                    continue;
                }
                // Filter out non-finite projected vertices (e.g. poles/far-antimeridian vertices
                // outside a projected CRS domain) so the ring remains closed instead of leaking
                // unmatched `run_delta` across scanlines. Zero-alloc on the all-finite hot path.
                let finite_ring: Vec<(f64, f64)>;
                let eff_ring: &[(f64, f64)] =
                    if ring.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
                        ring
                    } else {
                        finite_ring = ring
                            .iter()
                            .copied()
                            .filter(|&(x, y)| x.is_finite() && y.is_finite())
                            .collect();
                        if finite_ring.len() < 3 {
                            continue;
                        }
                        &finite_ring
                    };
                let sa = ring_signed_area(eff_ring);
                if !sa.is_finite() || sa.abs() < 1e-18 {
                    continue;
                }
                // Outer ring (ring_idx == 0) must be positively oriented (CCW: sa > 0);
                // Holes (ring_idx > 0) must be negatively oriented (CW: sa < 0) so they subtract.
                let need_reverse = if ring_idx == 0 { sa < 0.0 } else { sa > 0.0 };
                let n = eff_ring.len();
                let window = EdgeGridWindow {
                    c0: c0_i,
                    r0: r0_i,
                    win_w,
                    win_h,
                };
                if need_reverse {
                    for i in 0..n {
                        accumulate_edge_exact(eff_ring[(i + 1) % n], eff_ring[i], window, &mut st);
                    }
                } else {
                    for i in 0..n {
                        accumulate_edge_exact(eff_ring[i], eff_ring[(i + 1) % n], window, &mut st);
                    }
                }
            }

            // Single linear scanline pass per row: combine prefix run with boundary cell area.
            let area_slice = &st.area[..n_px];
            let delta_slice = &st.run_delta[..win_h * stride_delta];
            let serial_scan = |cov: &mut [f64]| {
                for row in 0..win_h {
                    let d_off = row * stride_delta;
                    let a_off = row * win_w;
                    let mut prefix = 0.0_f64;
                    for col in 0..win_w {
                        prefix += delta_slice[d_off + col];
                        let v = (prefix + area_slice[a_off + col]).clamp(0.0, 1.0);
                        if v > 1e-12 {
                            cov[a_off + col] = (cov[a_off + col] + v).min(1.0);
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if n_px >= 65_536 && win_h >= 16 {
                let threads = std::thread::available_parallelism()
                    .map(|p| p.get().clamp(2, 8))
                    .unwrap_or(4);
                let rows_per = win_h.div_ceil(threads);
                std::thread::scope(|s| {
                    for (ci, cov_chunk) in cov.chunks_mut(rows_per * win_w).enumerate() {
                        let r_start = ci * rows_per;
                        let n_rows = cov_chunk.len() / win_w;
                        s.spawn(move || {
                            for r in 0..n_rows {
                                let row = r_start + r;
                                let d_off = row * stride_delta;
                                let a_off = row * win_w;
                                let c_off = r * win_w;
                                let mut prefix = 0.0_f64;
                                for col in 0..win_w {
                                    prefix += delta_slice[d_off + col];
                                    let v = (prefix + area_slice[a_off + col]).clamp(0.0, 1.0);
                                    if v > 1e-12 {
                                        cov_chunk[c_off + col] =
                                            (cov_chunk[c_off + col] + v).min(1.0);
                                    }
                                }
                            }
                        });
                    }
                });
            } else {
                serial_scan(&mut cov);
            }
            #[cfg(target_arch = "wasm32")]
            serial_scan(&mut cov);
        }

        // Shrink oversized thread-local scratch buffers so blocking pool threads never retain
        // hundreds of MiB after a large 4096×4096 polygon request.
        const MAX_RETAINED_ELEMS: usize = 512 * 512;
        if st.area.capacity() > MAX_RETAINED_ELEMS {
            st.area = Vec::new();
        }
        if st.run_delta.capacity() > MAX_RETAINED_ELEMS {
            st.run_delta = Vec::new();
        }
        if st.t_breaks.capacity() > 4096 {
            st.t_breaks = Vec::new();
        }
    });

    rasterize_lines_and_points_into(
        lines_px,
        points_px,
        !polygons_px.is_empty(),
        c0,
        r0,
        win_w,
        win_h,
        &mut cov,
    );

    cov
}

/// Rasterize pixel-space polylines and points into an existing `cov` buffer over
/// `[c0..c0+win_w) × [r0..r0+win_h)`.
///
/// `has_polygons` controls mixed-geometry accumulation semantics: pure lines accumulate
/// unconstrained pixel-unit length and pure points accumulate counts, whereas when polygons are
/// present line coverage is capped at `1.0` and points set their pixel to `1.0`.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_lines_and_points_into(
    lines_px: &[Vec<(f64, f64)>],
    points_px: &[(f64, f64)],
    has_polygons: bool,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    cov: &mut [f64],
) {
    if win_w == 0 || win_h == 0 || cov.len() < win_w * win_h {
        return;
    }
    let c0_i = c0 as i64;
    let r0_i = r0 as i64;

    for_each_clipped_line_cell_segment(lines_px, c0, r0, win_w, win_h, |idx, a, b| {
        let length = (b.0 - a.0).hypot(b.1 - a.1);
        cov[idx] += length;
        if has_polygons {
            cov[idx] = cov[idx].min(1.0);
        }
    });

    // Point / MultiPoint: weight 1.0 per point at its containing pixel.
    // A point lying directly on the right (`px == c0 + win_w`) or bottom (`py == r0 + win_h`)
    // boundary of its own bounding window (e.g. MultiPoint extrema on a `max_size`-capped grid)
    // belongs to the last column/row of the window rather than being dropped.
    let c_min_f = c0_i as f64;
    let r_min_f = r0_i as f64;
    let c_max_f = (c0_i + win_w as i64) as f64;
    let r_max_f = (r0_i + win_h as i64) as f64;
    const EDGE_EPS: f64 = 1e-9;
    for &(px, py) in points_px {
        if px.is_finite() && py.is_finite() {
            if px < c_min_f - EDGE_EPS
                || px > c_max_f + EDGE_EPS
                || py < r_min_f - EDGE_EPS
                || py > r_max_f + EDGE_EPS
            {
                continue;
            }
            let c = (px.floor() as i64).clamp(c0_i, c0_i + win_w as i64 - 1);
            let r = (py.floor() as i64).clamp(r0_i, r0_i + win_h as i64 - 1);
            let idx = (r - r0_i) as usize * win_w + (c - c0_i) as usize;
            if !has_polygons && lines_px.is_empty() {
                cov[idx] += 1.0;
            } else {
                cov[idx] = 1.0;
            }
        }
    }
}

/// Visit the positive-length spans of a polyline with their window-local cell indices.
fn for_each_clipped_line_cell_segment(
    lines_px: &[Vec<(f64, f64)>],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    mut visit: impl FnMut(usize, (f64, f64), (f64, f64)),
) {
    for line in lines_px {
        for seg in line.windows(2) {
            visit_segment_cells(
                (c0..c0 + win_w, r0..r0 + win_h),
                seg[0],
                seg[1],
                SegmentBoundary::PositiveLength,
                |col, row, a, b| visit((row - r0) * win_w + (col - c0), a, b),
            );
        }
    }
}

/// Compute per-cell WGS84 geodesic segment lengths (metres) for `LineString` / `MultiLineString`
/// features over `[c0..c0+win_w) × [r0..r0+win_h)` using a caller-supplied pixel-to-`(lon, lat)`
/// mapping.
///
/// Returns [`ZonalError::InvalidGeometry`] if any clipped cell-edge endpoint maps to a non-finite
/// `(lon, lat)` coordinate or produces a non-finite segment length.
pub fn rasterize_line_geodesic_lengths_m_with<F>(
    lines_px: &[Vec<(f64, f64)>],
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    mut pixel_to_lonlat: F,
) -> Result<Vec<f64>, ZonalError>
where
    F: FnMut(f64, f64) -> (f64, f64),
{
    let mut len_m = vec![0.0_f64; win_w * win_h];
    if win_w == 0 || win_h == 0 || lines_px.is_empty() {
        return Ok(len_m);
    }
    let mut err: Option<ZonalError> = None;
    for_each_clipped_line_cell_segment(
        lines_px,
        c0,
        r0,
        win_w,
        win_h,
        |idx, (ax, ay), (bx, by)| {
            if err.is_some() {
                return;
            }
            let (lo0, la0) = pixel_to_lonlat(ax, ay);
            let (lo1, la1) = pixel_to_lonlat(bx, by);
            match wgs84_lonlat_segment_length_m(lo0, la0, lo1, la1) {
                Ok(seg_m) => len_m[idx] += seg_m,
                Err(e) => err = Some(e),
            }
        },
    );
    if let Some(e) = err {
        return Err(e);
    }
    Ok(len_m)
}

/// Compute per-cell WGS84 geodesic segment lengths (metres) for `LineString` / `MultiLineString`
/// features over `[c0..c0+win_w) × [r0..r0+win_h)` on an affine grid.
///
/// Returns [`ZonalError::InvalidGeometry`] if any clipped cell-edge endpoint maps to a non-finite
/// `(lon, lat)` coordinate or produces a non-finite segment length.
pub fn rasterize_line_geodesic_lengths_m(
    lines_px: &[Vec<(f64, f64)>],
    crs: &CrsModel,
    p2c: &Affine2D,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Result<Vec<f64>, ZonalError> {
    rasterize_line_geodesic_lengths_m_with(lines_px, c0, r0, win_w, win_h, |px, py| {
        let (sx, sy) = p2c.forward(px, py);
        crs.to_lonlat_deg(sx, sy)
    })
}

/// Exact shoelace area (in squared native IFD pixels) of a single polygon ring.
pub fn ring_area_px(ring: &[(f64, f64)]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let finite: Vec<(f64, f64)>;
    let eff: &[(f64, f64)] = if ring.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
        ring
    } else {
        finite = ring
            .iter()
            .copied()
            .filter(|&(x, y)| x.is_finite() && y.is_finite())
            .collect();
        if finite.len() < 3 {
            return 0.0;
        }
        &finite
    };
    ring_signed_area(eff).abs()
}

/// Largest grid [`polygon_union_area_px`] rasterizes a geometry's own extent on (2048²); larger
/// extents are measured on a proportionally coarser grid.
const UNION_AREA_MAX_CELLS: f64 = 4_194_304.0;

/// Area (in squared native pixels) of the union of a geometry's polygon parts, including any part
/// outside the raster, with overlapping parts counted once.
///
/// `planar_polys_px` holds one copy of each part, all projected without an antimeridian shift (see
/// [`PlanarParts`]); it is empty for a single part. On a geographic grid whose columns are linear
/// in longitude, `lon_period_px` is the width of one 360° turn in columns: the parts are then
/// measured on the wrapped longitude axis, so parts written a turn apart (`[-20, -10]` and
/// `[340, 350]`) count as the same ground, as they do when the raster is read. `parts_area_px` is
/// the exact sum of the parts' own areas ([`polygon_total_area_px`] over one copy each); it is
/// returned as is for a single part and bounds the result.
///
/// For several parts the union is measured from clamped coverage: from `window_cov` when the
/// caller rasterized it from exactly these polygons (no shifted copies) over
/// `[c0, c0 + win_w) × [r0, r0 + win_h)`, every vertex lies in that window and the window is no
/// wider than one turn (no extra work); otherwise by rasterizing the parts again over their own
/// extent (folded into one turn when it is wider), on a grid of at most 2048²
/// cells. Overlaps that only partly cover a pixel are measured at that clamped-coverage precision.
#[allow(clippy::too_many_arguments)]
pub fn polygon_union_area_px(
    planar_polys_px: &[Vec<Vec<(f64, f64)>>],
    parts_area_px: f64,
    lon_period_px: Option<f64>,
    window_cov: Option<&[f64]>,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> f64 {
    if planar_polys_px.len() <= 1 {
        return parts_area_px;
    }
    let exteriors = planar_polys_px.iter().filter_map(|poly| poly.first()).flatten();
    let Some([x0, y0, x1, y1]) = finite_points_bounds(exteriors) else {
        return parts_area_px;
    };
    // Fold only a whole number of columns per turn, so folded columns line up with each other.
    let period = lon_period_px
        .filter(|p| p.is_finite() && *p >= 1.0 && (p - p.round()).abs() < 1e-6)
        .map(f64::round);
    let in_window = x0 >= c0 as f64
        && y0 >= r0 as f64
        && x1 <= (c0 + win_w) as f64
        && y1 <= (r0 + win_h) as f64
        && period.is_none_or(|p| win_w as f64 <= p);
    let union = match window_cov {
        Some(cov) if in_window && cov.len() == win_w * win_h => cov.iter().sum::<f64>(),
        _ => {
            let (ox, oy) = (x0.floor(), y0.floor());
            let h = (y1 - oy).ceil().max(1.0);
            let fold = period.filter(|&p| x1 - ox > p);
            // Fast path: if all parts' bounding boxes (folded onto one turn when `fold` is active)
            // are pairwise disjoint, their union area is identically `parts_area_px` — skip the
            // expensive 2048² second-pass rasterization and ~100 MB transient buffer allocation.
            let mut bboxes: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(planar_polys_px.len());
            let mut self_wrapping = false;
            for poly in planar_polys_px {
                let Some(outer) = poly.first() else {
                    continue;
                };
                let Some([px0, py0, px1, py1]) = finite_points_bounds(outer) else {
                    continue;
                };
                if px1 <= px0 || py1 <= py0 {
                    continue;
                }
                if let Some(p) = fold {
                    if px1 - px0 >= p {
                        self_wrapping = true;
                        break;
                    }
                    let shift = ((px0 - ox) / p).floor() * p;
                    let a0 = px0 - ox - shift;
                    let a1 = px1 - ox - shift;
                    if a1 <= p {
                        bboxes.push((a0, py0, a1, py1));
                    } else {
                        bboxes.push((a0, py0, p, py1));
                        bboxes.push((0.0, py0, a1 - p, py1));
                    }
                } else {
                    bboxes.push((px0, py0, px1, py1));
                }
            }
            if !self_wrapping && bboxes.len() >= 2 {
                bboxes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut any_overlap = false;
                'sweep: for i in 0..bboxes.len() {
                    let (_, ay0, ax1, ay1) = bboxes[i];
                    for &(bx0, by0, _, by1) in &bboxes[i + 1..] {
                        if bx0 >= ax1 {
                            break;
                        }
                        if by0 < ay1 && by1 > ay0 {
                            any_overlap = true;
                            break 'sweep;
                        }
                    }
                }
                if !any_overlap {
                    return parts_area_px;
                }
            }
            let w = fold.unwrap_or_else(|| (x1 - ox).ceil().max(1.0));
            // Coarsen by k until the rounded grid fits, also for extreme aspect ratios; a folded
            // turn needs k to divide its width so the wrap lands on a cell edge.
            let fits = |k: f64| (w / k).ceil() * (h / k).ceil() <= UNION_AREA_MAX_CELLS;
            let mut k = ((w * h) / UNION_AREA_MAX_CELLS).sqrt().ceil().max(1.0);
            match fold {
                Some(p) => {
                    while !(fits(k) && p % k == 0.0) {
                        k += 1.0;
                    }
                }
                None => {
                    while !fits(k) {
                        k *= 2.0;
                    }
                }
            }
            let mut scaled: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
            for poly in planar_polys_px {
                // Each turn offset n at which the part reaches the window `[ox, ox + w)`.
                let (lo, hi) = poly.first().map_or((0.0, 0.0), |outer| {
                    outer.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(x, _)| {
                        (lo.min(x), hi.max(x))
                    })
                });
                let turns = match fold {
                    Some(p) if lo.is_finite() => {
                        ((lo - ox) / p).floor() as i64..=((hi - ox) / p).floor() as i64
                    }
                    _ => 0..=0,
                };
                for n in turns {
                    let dx = ox + n as f64 * fold.unwrap_or(0.0);
                    scaled.push(
                        poly.iter()
                            .map(|ring| {
                                ring.iter().map(|&(x, y)| ((x - dx) / k, (y - oy) / k)).collect()
                            })
                            .collect(),
                    );
                }
            }
            let (gw, gh) = ((w / k).ceil() as usize, (h / k).ceil() as usize);
            rasterize_exact_coverage(&scaled, &[], &[], 0, 0, gw, gh)
                .iter()
                .sum::<f64>()
                * k
                * k
        }
    };
    union.min(parts_area_px)
}

/// Width of one 360° longitude turn in pixel columns for a geographic grid whose columns map
/// linearly to longitude (no rotation), else `None`.
pub fn lon_period_px(pixel_to_crs: &cogzilla_raster::Affine2D, is_geographic: bool) -> Option<f64> {
    (is_geographic && pixel_to_crs.b == 0.0 && pixel_to_crs.d == 0.0 && pixel_to_crs.a != 0.0)
        .then(|| 360.0 / pixel_to_crs.a.abs())
}

/// Total unclipped area (in squared native IFD pixels) of a polygon / MultiPolygon in IFD pixel
/// coordinates, including any portion extending outside the raster extent.
pub fn polygon_total_area_px(polys_px: &[Vec<Vec<(f64, f64)>>]) -> f64 {
    let mut total = 0.0_f64;
    for poly in polys_px {
        if let Some(outer) = poly.first() {
            let mut a = ring_area_px(outer);
            for hole in poly.iter().skip(1) {
                a -= ring_area_px(hole);
            }
            total += a.max(0.0);
        }
    }
    total
}


/// One unshifted copy of each polygon part, collected while a projection loop pushes every
/// antimeridian-shifted copy of each part into its own list. Only multi-part geometries need it
/// ([`polygon_union_area_px`] returns the parts' area for one part), so it stays empty otherwise.
#[derive(Debug, Default)]
pub struct PlanarParts {
    multi: bool,
    shifted: bool,
    pub polys_px: Vec<Vec<Vec<(f64, f64)>>>,
    /// The grid's [`lon_period_px`], passed on to [`polygon_union_area_px`].
    pub lon_period_px: Option<f64>,
}

impl PlanarParts {
    pub fn new(parts: usize, lon_period_px: Option<f64>) -> Self {
        Self { multi: parts > 1, shifted: false, polys_px: Vec::new(), lon_period_px }
    }

    /// Record one part, given its shifts and its projected copies in the same order; `project`
    /// projects the part with a given shift, and runs only when no copy is unshifted.
    pub fn add(
        &mut self,
        shifts: &[f64],
        copies: &[Vec<Vec<(f64, f64)>>],
        project: impl FnOnce(f64) -> Vec<Vec<(f64, f64)>>,
    ) {
        self.shifted |= copies.len() > 1;
        if !self.multi {
            return;
        }
        if copies.len() == 1 {
            // A single copy is already normalized into the raster's periodic longitude frame
            // (e.g. `[-20, -10]` shifted by `+360` aligns with `[340, 350]` on a `0..360` raster).
            self.polys_px.push(copies[0].clone());
        } else {
            match shifts.iter().position(|&s| s == 0.0) {
                Some(i) => self.polys_px.push(copies[i].clone()),
                None => self.polys_px.push(project(0.0)),
            }
        }
    }

    /// Whether coverage rasterized from all copies can stand in for the union: no part had more
    /// than one copy. (A part whose only copy is shifted puts its unshifted copy outside the
    /// window, which [`polygon_union_area_px`] already checks.)
    pub fn coverage_matches(&self) -> bool {
        !self.shifted
    }
}

#[derive(Debug)]
pub struct ProjectedMaskWindow {
    pub polys_px: Vec<Vec<Vec<(f64, f64)>>>,
    /// One unshifted copy per polygon part, for [`polygon_union_area_px`].
    pub planar: PlanarParts,
    pub poly_area_px: f64,
    pub lines_px: Vec<Vec<(f64, f64)>>,
    pub pts_px: Vec<(f64, f64)>,
    pub c0: usize,
    pub c1: usize,
    pub r0: usize,
    pub r1: usize,
    pub clipped_outside: bool,
}

impl ProjectedMaskWindow {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.c1 <= self.c0 || self.r1 <= self.r0
    }

    #[inline]
    pub fn max_dim(&self) -> usize {
        (self.c1 - self.c0).max(self.r1 - self.r0)
    }
}

#[inline]
pub fn geom_kind_for_mask(pm: &PolygonMask) -> ZonalGeomKind {
    if !pm.polygons.is_empty() {
        ZonalGeomKind::Polygon
    } else if !pm.lines.is_empty() {
        ZonalGeomKind::Line
    } else {
        ZonalGeomKind::Point
    }
}

#[inline]
pub fn insert_empty_geom_fields(
    geom_kind: ZonalGeomKind,
    o: &mut serde_json::Map<String, serde_json::Value>,
) {
    match geom_kind {
        ZonalGeomKind::Polygon => {
            o.insert("area".into(), serde_json::json!(0.0));
        }
        ZonalGeomKind::Line => {
            o.insert("area".into(), serde_json::Value::Null);
            o.insert("length".into(), serde_json::json!(0.0));
        }
        ZonalGeomKind::Point => {
            o.insert("area".into(), serde_json::Value::Null);
        }
    }
}

/// Shared CRS-to-pixel projector unifying COG IFD masks, bbox all-touched masks, and zone burning.
#[derive(Clone, Copy)]
pub(crate) struct GridProjector<'a> {
    pub(crate) target_crs: &'a CrsModel,
    crs_to_pixel: Affine2D,
    gcp_poly: Option<&'a cogzilla_tiff::GcpPoly>,
    pub(crate) is_geo: bool,
    is_wgs84_geo: bool,
    densify_lonlat: bool,
    lon_span: Option<(f64, f64)>,
    lon_span_eps: f64,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

fn affine_lon_span(affine: &Affine2D, width: usize, height: usize) -> (f64, f64) {
    let (w, h) = (width as f64, height as f64);
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].into_iter()
        .map(|(c, r)| affine.forward(c, r).0)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| (lo.min(x), hi.max(x)))
}

impl<'a> GridProjector<'a> {
    pub(crate) fn from_ifd(
        ifd: &'a cogzilla_tiff::IfdMeta,
        crs: &'a CrsModel,
        is_geo: bool,
        densify_lonlat: bool,
    ) -> Result<Self, ZonalError> {
        let crs_to_pixel = ifd
            .pixel_to_crs
            .invert()
            .ok_or(ZonalError::SingularTransform)?;
        let lon_span = is_geo.then(|| affine_lon_span(&ifd.pixel_to_crs, ifd.width as usize, ifd.height as usize));
        Ok(Self {
            target_crs: crs,
            crs_to_pixel,
            gcp_poly: ifd.gcp_poly.as_deref(),
            is_geo,
            is_wgs84_geo: crs.is_wgs84_degrees(),
            densify_lonlat: densify_lonlat || ifd.gcp_poly.is_some(),
            lon_span,
            lon_span_eps: 0.0,
            width: ifd.width as usize,
            height: ifd.height as usize,
        })
    }

    pub(crate) fn from_bbox(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        dst_crs: &'a CrsModel,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let dlx = (bbox[2] - bbox[0]) / (width as f64);
        let dly = (bbox[3] - bbox[1]) / (height as f64);
        if !dlx.is_finite() || !dly.is_finite() || dlx <= 0.0 || dly <= 0.0 {
            return None;
        }
        let crs_to_pixel = Affine2D {
            a: 1.0 / dlx,
            b: 0.0,
            c: -bbox[0] / dlx,
            d: 0.0,
            e: -1.0 / dly,
            f: bbox[3] / dly,
        };
        let is_wgs84_geo = dst_crs.is_wgs84_degrees();
        Some(Self {
            target_crs: dst_crs,
            crs_to_pixel,
            gcp_poly: None,
            is_geo: is_wgs84_geo,
            is_wgs84_geo,
            densify_lonlat: !is_wgs84_geo,
            lon_span: is_wgs84_geo.then_some((bbox[0], bbox[2])),
            lon_span_eps: 0.0,
            width,
            height,
        })
    }

    pub(crate) fn from_affine(
        target_affine: Affine2D,
        width: usize,
        height: usize,
        target_crs: &'a CrsModel,
    ) -> Result<Self, ZonalError> {
        let crs_to_pixel = target_affine
            .invert()
            .ok_or(ZonalError::SingularTransform)?;
        let is_geo = target_crs.is_geographic();
        let lon_span = is_geo.then(|| affine_lon_span(&target_affine, width, height));
        Ok(Self {
            target_crs,
            crs_to_pixel,
            gcp_poly: None,
            is_geo,
            is_wgs84_geo: target_crs.is_wgs84_degrees(),
            densify_lonlat: !is_geo,
            lon_span,
            lon_span_eps: 1e-9,
            width,
            height,
        })
    }

    #[inline]
    pub(crate) fn target_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        if let Some(poly) = self.gcp_poly {
            cogzilla_proj::gcp_crs_to_pixel(poly, x, y)
        } else {
            self.crs_to_pixel.forward(x, y)
        }
    }

    #[inline]
    pub(crate) fn lon_shifts(&self, lonlat: &[(f64, f64)]) -> Vec<f64> {
        self.lon_span
            .map(|span| ring_lon_shifts_tol(lonlat, span, self.lon_span_eps))
            .unwrap_or_else(|| vec![0.0])
    }

    #[inline]
    pub(crate) fn shift_point_lon(&self, lon: f64) -> f64 {
        self.lon_span
            .map(|span| point_lon_shift(lon, span))
            .unwrap_or(lon)
    }

    #[inline]
    pub(crate) fn lonlat_to_target_crs(
        &self,
        lon: f64,
        lat: f64,
        lon_shift_deg: f64,
    ) -> (f64, f64) {
        lonlat_to_dataset_crs(
            self.target_crs,
            self.is_geo,
            self.is_wgs84_geo,
            lon_shift_deg,
            lon,
            lat,
        )
    }

    #[inline]
    pub(crate) fn lonlat_to_pixel_raw(
        &self,
        lon: f64,
        lat: f64,
        lon_shift_deg: f64,
    ) -> (f64, f64) {
        let (sx, sy) = self.lonlat_to_target_crs(lon, lat, lon_shift_deg);
        self.target_to_pixel(sx, sy)
    }

    pub(crate) fn project_ring(
        &self,
        ring: &[(f64, f64)],
        lon_shift_deg: f64,
        total_vertices_hint: usize,
    ) -> Vec<(f64, f64)> {
        densify_ring_lonlat_to_pixel(
            ring,
            &RingToPixelOpts {
                crs: self.target_crs,
                crs_to_pixel: &self.crs_to_pixel,
                gcp_poly: self.gcp_poly,
                is_geo_dataset: self.is_geo,
                densify_lonlat: self.densify_lonlat,
                lon_shift_deg,
                total_vertices_hint,
            },
        )
    }

    /// Project straight source edges for exact-grid statistics, measuring midpoint
    /// chord error in target pixels. Probe both halves to catch inflections.
    pub(crate) fn project_grid_path(
        &self, path: &[(f64, f64)], shift: f64, closed: bool,
    ) -> Vec<(f64, f64)> {
        type Pt = (f64, f64);
        fn edge(
            a: Pt, b: Pt, pa: Pt, pb: Pt, depth: u32,
            project: &impl Fn(Pt) -> Pt, out: &mut Vec<Pt>,
        ) {
            let m = (a.0.midpoint(b.0), a.1.midpoint(b.1));
            let pm = project(m);
            let (dx, dy) = (pb.0 - pa.0, pb.1 - pa.1);
            let length = dx.hypot(dy);
            let (x, y) = (pm.0 - pa.0, pm.1 - pa.1);
            let error = if length > 0.0 {
                let (ux, uy) = (dx / length, dy / length);
                let along = (x * ux + y * uy).clamp(0.0, length);
                (x - along * ux).hypot(y - along * uy)
            } else {
                x.hypot(y)
            };
            let tolerance = (length * 1e-6).clamp(1e-6, 0.01);
            if depth < 16 && error.is_finite() && (depth == 0 || error > tolerance) {
                edge(a, m, pa, pm, depth + 1, project, out);
                edge(m, b, pm, pb, depth + 1, project, out);
            } else {
                out.push((snap_near_int(pb.0), snap_near_int(pb.1)));
            }
        }
        let Some(&first) = path.first() else { return Vec::new() };
        let project = |(x, y)| self.lonlat_to_pixel_raw(x, y, shift);
        let mut a = first;
        let mut pa = project(a);
        let mut out = vec![(snap_near_int(pa.0), snap_near_int(pa.1))];
        let closing = (closed && path.last() != Some(&first)).then_some(&first);
        for &b in path[1..].iter().chain(closing) {
            let pb = project(b);
            if self.is_wgs84_geo {
                out.push((snap_near_int(pb.0), snap_near_int(pb.1)));
            } else {
                edge(a, b, pa, pb, 0, &project, &mut out);
            }
            a = b;
            pa = pb;
        }
        out
    }

    pub(crate) fn project_ring_finite(
        &self,
        ring: &[(f64, f64)],
        lon_shift_deg: f64,
        total_vertices_hint: usize,
    ) -> Vec<(f64, f64)> {
        self.project_ring(ring, lon_shift_deg, total_vertices_hint)
            .into_iter()
            .filter(|&(px, py)| px.is_finite() && py.is_finite())
            .collect()
    }

    /// Stream consecutive densified, unsnapped pixel segments for a lon/lat polyline without
    /// allocating an intermediate vertex buffer.
    pub(crate) fn for_each_densified_segment(
        &self,
        line: &[(f64, f64)],
        lon_shift_deg: f64,
        total_vertices_hint: usize,
        mut on_seg: impl FnMut((f64, f64), (f64, f64)),
    ) {
        let mut prev: Option<(f64, f64)> = None;
        visit_densified_lonlat(line, self.densify_lonlat, total_vertices_hint, false, |lon, lat| {
            let curr = self.lonlat_to_pixel_raw(lon, lat, lon_shift_deg);
            if let Some(p) = prev {
                on_seg(p, curr);
            }
            prev = Some(curr);
        });
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RasterWindow {
    pub(crate) c0: usize,
    pub(crate) r0: usize,
    pub(crate) win_w: usize,
    pub(crate) win_h: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl RasterWindow {
    #[inline]
    pub(crate) fn full(width: usize, height: usize) -> Self {
        Self {
            c0: 0,
            r0: 0,
            win_w: width,
            win_h: height,
            width,
            height,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum TouchedPolicy {
    /// `PolygonMask::rasterize_all_touched` semantics: positive exact coverage for polygons
    /// and `1e-9` edge-clamped point acceptance.
    Mask,
    /// `burn` discrete `all_touched` semantics: positive exact coverage + ring-edge DDA for
    /// polygons and strict `[0, width) × [0, height)` point acceptance.
    Burn,
}

pub(crate) struct TouchedRasterizer<F> {
    window: RasterWindow,
    policy: TouchedPolicy,
    emit: F,
}

impl<F: FnMut(usize, usize)> TouchedRasterizer<F> {
    #[inline]
    pub(crate) fn new(window: RasterWindow, policy: TouchedPolicy, emit: F) -> Self {
        Self {
            window,
            policy,
            emit,
        }
    }

    pub(crate) fn polygons(&mut self, polys_px: &[Vec<Vec<(f64, f64)>>]) {
        if polys_px.is_empty() {
            return;
        }
        let RasterWindow { c0, r0, win_w, win_h, .. } = self.window;
        let cov = rasterize_exact_coverage(polys_px, &[], &[], c0, r0, win_w, win_h);
        for lr in 0..win_h {
            let row = r0 + lr;
            let base = lr * win_w;
            for lc in 0..win_w {
                if cov[base + lc] > 0.0 {
                    (self.emit)(c0 + lc, row);
                }
            }
        }
        if matches!(self.policy, TouchedPolicy::Burn) {
            for poly in polys_px {
                for ring in poly {
                    let n = ring.len();
                    for i in 0..n {
                        self.segment(ring[i], ring[(i + 1) % n]);
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn segment(&mut self, from: (f64, f64), to: (f64, f64)) {
        visit_segment_cells(
            (0..self.window.width, 0..self.window.height),
            from,
            to,
            SegmentBoundary::FloorEndpoints,
            |col, row, _, _| (self.emit)(col, row),
        );
    }

    #[inline]
    pub(crate) fn line(&mut self, line_px: &[(f64, f64)]) {
        for seg in line_px.windows(2) {
            self.segment(seg[0], seg[1]);
        }
    }

    #[inline]
    pub(crate) fn point(&mut self, (fx, fy): (f64, f64)) -> bool {
        let w = self.window.width;
        let h = self.window.height;
        match self.policy {
            TouchedPolicy::Mask => {
                const EDGE_EPS: f64 = 1e-9;
                if fx.is_finite()
                    && fy.is_finite()
                    && fx >= -EDGE_EPS
                    && fx <= (w as f64) + EDGE_EPS
                    && fy >= -EDGE_EPS
                    && fy <= (h as f64) + EDGE_EPS
                {
                    let ix = (fx.floor() as isize).clamp(0, (w as isize) - 1);
                    let iy = (fy.floor() as isize).clamp(0, (h as isize) - 1);
                    (self.emit)(ix as usize, iy as usize);
                    true
                } else {
                    false
                }
            }
            TouchedPolicy::Burn => {
                let col = fx.floor() as isize;
                let row = fy.floor() as isize;
                if col >= 0 && col < w as isize && row >= 0 && row < h as isize {
                    (self.emit)(col as usize, row as usize);
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// Project a [`PolygonMask`] onto `ifd`'s pixel grid, densifying geodesic edges when needed and
/// returning the clamped `[c0, c1) × [r0, r1)` pixel window.
pub fn project_mask_to_ifd(
    pm: &PolygonMask,
    crs: &CrsModel,
    ifd: &cogzilla_tiff::IfdMeta,
    is_geo: bool,
    densify_lonlat: bool,
    total_verts: usize,
) -> Result<ProjectedMaskWindow, ZonalError> {
    let proj = GridProjector::from_ifd(ifd, crs, is_geo, densify_lonlat)?;
    let mut bounds = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let mut include_pt = |c: f64, r: f64, pad: f64| -> bool {
        if c.is_finite() && r.is_finite() {
            bounds.0 = bounds.0.min(c);
            bounds.1 = bounds.1.max(c + pad);
            bounds.2 = bounds.2.min(r);
            bounds.3 = bounds.3.max(r + pad);
            true
        } else {
            false
        }
    };

    let mut polys_px = Vec::with_capacity(pm.polygons.len());
    let mut poly_area_px = 0.0_f64;
    let mut planar = PlanarParts::new(
        pm.polygons.len(),
        if ifd.gcp_poly.is_some() { None } else { lon_period_px(&ifd.pixel_to_crs, is_geo) },
    );
    let project_poly = |poly: &Vec<Vec<(f64, f64)>>, shift: f64| -> Vec<Vec<(f64, f64)>> {
        poly.iter()
            .map(|ring| proj.project_ring(ring, shift, total_verts))
            .collect()
    };
    for poly in &pm.polygons {
        let shifts = poly
            .first()
            .map(|outer| proj.lon_shifts(outer))
            .unwrap_or_else(|| vec![0.0]);
        let copies: Vec<_> = shifts.iter().map(|&shift| project_poly(poly, shift)).collect();
        for &(c, r) in copies.iter().flatten().flatten() {
            include_pt(c, r, 0.0);
        }
        if let Some(first) = copies.first() {
            poly_area_px += polygon_total_area_px(std::slice::from_ref(first));
        }
        planar.add(&shifts, &copies, |shift| project_poly(poly, shift));
        polys_px.extend(copies);
    }

    let mut lines_px = Vec::with_capacity(pm.lines.len());
    for line in &pm.lines {
        for shift in proj.lon_shifts(line) {
            let lp = proj.project_ring(line, shift, total_verts);
            for &(c, r) in &lp {
                include_pt(c, r, 1.0);
            }
            lines_px.push(lp);
        }
    }

    let mut pts_px = Vec::with_capacity(pm.points.len());
    for &(lon, lat) in &pm.points {
        let adj_lon = proj.shift_point_lon(lon);
        let (sx, sy) = proj.lonlat_to_target_crs(lon, lat, adj_lon - lon);
        let (c, r) = ifd.crs_to_pixel_pt(sx, sy);
        if include_pt(c, r, 1.0) {
            pts_px.push((c, r));
        }
    }

    let (min_c, max_c, min_r, max_r) = bounds;

    if !min_c.is_finite() || !min_r.is_finite() {
        return Ok(ProjectedMaskWindow {
            polys_px,
            planar,
            poly_area_px,
            lines_px,
            pts_px,
            c0: 0,
            c1: 0,
            r0: 0,
            r1: 0,
            clipped_outside: false,
        });
    }
    let wf = proj.width as f64;
    let hf = proj.height as f64;
    let clipped_outside = min_c < 0.0 || max_c > wf || min_r < 0.0 || max_r > hf;
    let c0 = min_c.floor().clamp(0.0, wf) as usize;
    let c1 = max_c.ceil().clamp(c0 as f64, wf) as usize;
    let r0 = min_r.floor().clamp(0.0, hf) as usize;
    let r1 = max_r.ceil().clamp(r0 as f64, hf) as usize;
    Ok(ProjectedMaskWindow {
        polys_px,
        planar,
        poly_area_px,
        lines_px,
        pts_px,
        c0,
        c1,
        r0,
        r1,
        clipped_outside,
    })
}

impl PolygonMask {
    /// Rasterize the polygon onto a `(w, h)` grid covering `bbox` in `dst_crs` using GDAL's
    /// `ALL_TOUCHED=TRUE` semantics: a pixel is `true` if its center is inside the polygon OR
    /// any polygon ring edge intersects the pixel cell `[px, px+1] x [py, py+1]`.
    pub fn rasterize_all_touched(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &cogzilla_proj::CrsModel,
    ) -> Vec<bool> {
        let mut mask = vec![false; w * h];
        let Some(proj) = GridProjector::from_bbox(bbox, w, h, dst_crs) else {
            return mask;
        };
        let is_wgs84_geo = dst_crs.is_wgs84_degrees();
        let is_merc = matches!(
            dst_crs,
            cogzilla_proj::CrsModel::Epsg3857 | cogzilla_proj::CrsModel::WorldMercator
        );
        let mut shifts_buf = [0.0_f64; 3];
        let mut n_shifts = 1usize;
        if is_wgs84_geo || is_merc {
            if (is_wgs84_geo && bbox[2] > 180.0) || self.bbox[0] < -180.0 {
                shifts_buf[n_shifts] = 360.0;
                n_shifts += 1;
            }
            if (is_wgs84_geo && bbox[0] < -180.0) || self.bbox[2] > 180.0 {
                shifts_buf[n_shifts] = -360.0;
                n_shifts += 1;
            }
        }
        let shifts = &shifts_buf[..n_shifts];

        let mut rast = TouchedRasterizer::new(
            RasterWindow::full(w, h),
            TouchedPolicy::Mask,
            |col, row| mask[row * w + col] = true,
        );

        if !self.polygons.is_empty() {
            let total_verts: usize = self.polygons.iter().flatten().map(Vec::len).sum();
            let mut polys_px: Vec<Vec<Vec<(f64, f64)>>> =
                Vec::with_capacity(self.polygons.len() * shifts.len());
            for poly in &self.polygons {
                for &lon_shift in shifts {
                    let mut rings_px: Vec<Vec<(f64, f64)>> = Vec::with_capacity(poly.len());
                    let mut outer_ok = true;
                    for (ring_idx, ring) in poly.iter().enumerate() {
                        let rpx = proj.project_ring_finite(ring, lon_shift, total_verts);
                        if rpx.len() >= 3 {
                            rings_px.push(rpx);
                        } else if ring_idx == 0 {
                            // Never promote a hole ring to exterior when the outer ring is clipped away.
                            outer_ok = false;
                            break;
                        }
                    }
                    if outer_ok && !rings_px.is_empty() {
                        polys_px.push(rings_px);
                    }
                }
            }
            rast.polygons(&polys_px);
        }

        for line in &self.lines {
            for &lon_shift in shifts {
                proj.for_each_densified_segment(line, lon_shift, line.len(), |a, b| {
                    rast.segment(a, b);
                });
            }
        }

        for &(lon, lat) in &self.points {
            if proj.is_geo {
                let adj_lon = proj.shift_point_lon(lon);
                rast.point(proj.lonlat_to_pixel_raw(lon, lat, adj_lon - lon));
            } else {
                for &lon_shift in shifts {
                    if rast.point(proj.lonlat_to_pixel_raw(lon, lat, lon_shift)) {
                        break;
                    }
                }
            }
        }

        mask
    }

    /// Rasterize the polygon into a compact 1-bit-per-pixel `Vec<u32>` mask (64× smaller than
    /// `Exact2D` `f32` coords) and return `(mask_bits, covered_pixel_count)`.
    pub fn rasterize_all_touched_bits(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &cogzilla_proj::CrsModel,
    ) -> (Vec<u32>, usize) {
        let bools = self.rasterize_all_touched(w, h, bbox, dst_crs);
        let n = bools.len();
        let n_words = n.div_ceil(32);
        let mut words = vec![0u32; n_words];
        let pack_chunk = |word_start: usize, dst: &mut [u32]| -> usize {
            let mut covered = 0usize;
            for (i, w_out) in dst.iter_mut().enumerate() {
                let base = (word_start + i) * 32;
                let end = (base + 32).min(n);
                let mut acc = 0u32;
                for (bit, &b) in bools[base..end].iter().enumerate() {
                    if b {
                        acc |= 1u32 << bit;
                    }
                }
                *w_out = acc;
                covered += acc.count_ones() as usize;
            }
            covered
        };
        #[cfg(not(target_arch = "wasm32"))]
        let covered = if n_words >= 4096 {
            let threads = std::thread::available_parallelism()
                .map(|p| p.get().clamp(2, 8))
                .unwrap_or(4);
            let words_per = n_words.div_ceil(threads);
            std::thread::scope(|s| {
                let handles: Vec<_> = words
                    .chunks_mut(words_per)
                    .enumerate()
                    .map(|(ci, chunk)| {
                        let w0 = ci * words_per;
                        s.spawn(move || pack_chunk(w0, chunk))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
            })
        } else {
            pack_chunk(0, &mut words)
        };
        #[cfg(target_arch = "wasm32")]
        let covered = pack_chunk(0, &mut words);
        (words, covered)
    }
}

/// Which cells own contacts at grid boundaries during a segment traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentBoundary {
    /// Emit only positive-length spans. Grid-aligned spans belong to their floor cell.
    PositiveLength,
    /// Also emit the floor cells of both clipped endpoints. The zonal burner assigns
    /// contacts along the outer right and bottom boundaries to the last column and row.
    FloorEndpoints,
    /// Tiler all-touched burn. Within one row or column both endpoint floors count.
    /// Otherwise the smaller-x endpoint and interior grid corners own their floor cell,
    /// and a cell touched only at the larger-x endpoint is excluded.
    AllTouched,
}

// Pin each cut to its window edge before walking the cells.
fn clip_axis(
    bounds: &Range<usize>,
    (a, p): (&mut f64, &mut f64),
    (b, q): (&mut f64, &mut f64),
    intersect: impl Fn(f64) -> f64,
) -> bool {
    let (lo, hi) = (bounds.start as f64, bounds.end as f64);
    if a.max(*b) < lo || a.min(*b) > hi {
        return false;
    }
    let (min, max) = (p.min(*q), p.max(*q));
    for (v, other) in [(a, p), (b, q)] {
        if *v < lo || *v > hi {
            *v = v.clamp(lo, hi);
            *other = intersect(*v).clamp(min, max);
        }
    }
    true
}

/// Walk a segment through the given column and row ranges in input order.
/// The callback receives absolute pixel indices and entry and exit points in the
/// input pixel coordinate system. A point-only contact has equal entry and exit.
/// Empty windows, non-finite coordinates and segments outside the window emit nothing.
pub fn visit_segment_cells(
    (cols, rows): (Range<usize>, Range<usize>),
    mut from: (f64, f64),
    mut to: (f64, f64),
    boundary: SegmentBoundary,
    mut emit: impl FnMut(usize, usize, (f64, f64), (f64, f64)),
) {
    if cols.is_empty()
        || rows.is_empty()
        || ![from.0, from.1, to.0, to.1].into_iter().all(f64::is_finite)
    {
        return;
    }
    let single_strip = from.0.floor() == to.0.floor() || from.1.floor() == to.1.floor();
    let increasing_x = from.0 <= to.0;
    let descending = increasing_x != (from.1 <= to.1);

    // Keep the same line equation for clipping and for grid crossings. Deriving a
    // new slope from rounded clip points can move an exact corner into a side cell.
    // Scale the axes independently by powers of two to keep the determinant finite.
    let axis_scale = |a: f64, b: f64| {
        let magnitude = a.abs().max(b.abs()).max(1.0);
        f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits())
    };
    let sx = axis_scale(from.0, to.0);
    let sy = axis_scale(from.1, to.1);
    let dx = to.0 / sx - from.0 / sx;
    let dy = to.1 / sy - from.1 / sy;
    let near = if from.0.abs().max(from.1.abs()) <= to.0.abs().max(to.1.abs()) {
        from
    } else {
        to
    };
    // Anchor at a nearby endpoint coordinate where possible, so subpixel offsets
    // survive translation on large grids. Otherwise evaluate from the grid origin.
    let origin = |p: f64, bounds: &Range<usize>| {
        if (bounds.start as f64..=bounds.end as f64).contains(&p) { p } else { 0.0 }
    };
    let x0 = origin(near.0, &cols) / sx;
    let y0 = origin(near.1, &rows) / sy;
    // Compensate the rounded product when testing which side of an exact corner we cross.
    let cross = |x: f64, y: f64| {
        let product = dy * x;
        dx.mul_add(y, -product) - dy.mul_add(x, -product)
    };
    let offset = cross(near.0 / sx - x0, near.1 / sy - y0);
    let y_at = |x| (y0 + dy.mul_add(x / sx - x0, offset) / dx) * sy;
    let x_at = |y| (x0 + dx.mul_add(y / sy - y0, -offset) / dy) * sx;

    if !clip_axis(&cols, (&mut from.0, &mut from.1), (&mut to.0, &mut to.1), y_at)
        || !clip_axis(&rows, (&mut from.1, &mut from.0), (&mut to.1, &mut to.0), x_at)
    {
        return;
    }

    let cell = |(x, y): (f64, f64)| {
        let (col, row) = (x as usize, y as usize);
        if boundary == SegmentBoundary::FloorEndpoints {
            (col.min(cols.end - 1), row.min(rows.end - 1))
        } else {
            (col, row)
        }
    };
    let (mut col, mut row) = cell(from);
    let (end_col, end_row) = cell(to);
    let left = if increasing_x { from } else { to };
    let mut entry = from;
    loop {
        // Compare the next vertical and horizontal grid crossings on the line.
        // Each step advances at least one index toward the clipped endpoint.
        let x = (col + usize::from(col < end_col)) as f64;
        let y = (row + usize::from(row < end_row)) as f64;
        let done = col == end_col && row == end_row;
        let (step_x, step_y) = if col == end_col {
            (false, !done)
        } else if row == end_row {
            (true, false)
        } else {
            let side = cross(x / sx - x0, y / sy - y0) - offset;
            let side = if descending { -side } else { side };
            (side >= 0.0, side <= 0.0)
        };
        let exit = if done || (step_x && x == to.0) || (step_y && y == to.1) {
            to
        } else if (step_x && x == from.0) || (step_y && y == from.1) {
            from
        } else if step_x && step_y {
            (x, y)
        } else if step_x {
            (x, y_at(x))
        } else {
            (x_at(y), y)
        };
        let owns_contact = match boundary {
            SegmentBoundary::PositiveLength => false,
            SegmentBoundary::FloorEndpoints => true,
            SegmentBoundary::AllTouched => single_strip || (from != to && entry == left),
        };
        if (entry != exit || owns_contact) && cols.contains(&col) && rows.contains(&row) {
            emit(col, row, entry, exit);
        }
        if done {
            break;
        }
        if boundary == SegmentBoundary::AllTouched && step_x && step_y && descending {
            // At a descending corner the floor cell is neither adjacent positive span.
            let (cx, cy) = cell(exit);
            if cols.contains(&cx) && rows.contains(&cy) {
                emit(cx, cy, exit, exit);
            }
        }
        if step_x {
            col = if col < end_col { col + 1 } else { col - 1 };
        }
        if step_y {
            row = if row < end_row { row + 1 } else { row - 1 };
        }
        entry = exit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiff::IfdMeta;

    fn sq(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Vec<(f64, f64)>> {
        vec![vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
    }

    #[test]
    fn dda_stops_at_floor_cell_of_terminal_corner_in_both_directions() {
        for (a, b) in [((0.5, 3.5), (2.0, 2.0)), ((2.0, 2.0), (0.5, 3.5))] {
            let mut cells = Vec::new();
            TouchedRasterizer::new(RasterWindow::full(5, 5), TouchedPolicy::Burn, |x, y| {
                cells.push((x, y));
            })
            .segment(a, b);
            cells.sort_unstable();
            assert_eq!(cells, [(0, 3), (1, 2), (2, 2)]);
        }
    }

    #[test]
    fn far_line_endpoints_preserve_whole_pixel_lengths() {
        let a = (0.0, 0.5);
        let b = (2.0_f64.powi(50), 0.5);
        for line in [vec![a, b], vec![b, a]] {
            assert_eq!(rasterize_exact_coverage(&[], &[line], &[], 0, 0, 4, 1), [1.0; 4]);
        }
    }

    #[test]
    fn clipping_keeps_exact_diagonal_on_grid_corners() {
        let line = vec![(-2.0, -2.0), (2.5, 2.5)];
        let cov = rasterize_exact_coverage(&[], &[line], &[], 0, 0, 2, 2);
        assert_eq!(cov, [2.0_f64.sqrt(), 0.0, 0.0, 2.0_f64.sqrt()]);
    }

    #[test]
    fn short_crossing_emits_ordered_spans_in_offset_window() {
        let a = (10.0_f64.next_down(), 7.5);
        let b = (10.0_f64.next_up(), 7.5);
        let edge = (10.0, 7.5);
        for (from, to, first, last) in [(a, b, 9, 10), (b, a, 10, 9)] {
            let mut spans = Vec::new();
            visit_segment_cells(
                (9..11, 7..8),
                from,
                to,
                SegmentBoundary::PositiveLength,
                |col, row, entry, exit| spans.push((col, row, entry, exit)),
            );
            assert_eq!(spans, [(first, 7, from, edge), (last, 7, edge, to)]);
        }
    }

    #[test]
    fn translated_unit_cell_keeps_its_orientation_and_coverage() {
        for origin in [0, 100_000_000] {
            let a = origin as f64;
            let poly = sq(a, a, a + 1.0, a + 1.0);
            assert_eq!(ring_area_px(&poly[0]), 1.0);
            assert_eq!(rasterize_exact_coverage(&[poly], &[], &[], origin, origin, 1, 1), [1.0]);
        }
    }

    #[test]
    fn rotated_ifd_longitude_wrap_reaches_bottom_row() {
        let ifd = test_ifd(2, 2, Affine2D::from_gdal([178.0, 0.1, 2.0, 2.0, 0.0, -1.0]));
        let pm = mask_from_geom("Point", serde_json::json!([-178.95, 0.5]));
        let window = project_mask_to_ifd(&pm, &CrsModel::Geographic, &ifd, true, false, 1).unwrap();
        let (x, y) = window.pts_px[0];
        assert!((x - 0.5).abs() < 1e-10 && (y - 1.5).abs() < 1e-10);
        assert_eq!((window.c0, window.c1, window.r0, window.r1), (0, 2, 1, 2));
    }

    #[test]
    fn union_area_counts_overlap_once_inside_the_window() {
        let polys = vec![sq(1.0, 1.0, 6.0, 6.0), sq(4.0, 4.0, 9.0, 9.0)];
        let cov = rasterize_exact_coverage(&polys, &[], &[], 0, 0, 10, 10);
        let parts = polygon_total_area_px(&polys);
        assert_eq!(parts, 50.0);
        let union = polygon_union_area_px(&polys, parts, None, Some(&cov), 0, 0, 10, 10);
        assert!((union - 46.0).abs() < 1e-9, "{union}");
        // Without the window coverage it rasterizes the extent itself and agrees.
        let union = polygon_union_area_px(&polys, parts, None, None, 0, 0, 10, 10);
        assert!((union - 46.0).abs() < 1e-9, "{union}");
    }

    #[test]
    fn union_area_counts_overlap_once_outside_the_window() {
        // Two identical 20x10 parts over a 10x10 window: the union is 200, not 400 or 300.
        let polys = vec![sq(0.0, 0.0, 20.0, 10.0), sq(0.0, 0.0, 20.0, 10.0)];
        let cov = rasterize_exact_coverage(&polys, &[], &[], 0, 0, 10, 10);
        let union =
            polygon_union_area_px(&polys, polygon_total_area_px(&polys), None, Some(&cov), 0, 0, 10, 10);
        assert!((union - 200.0).abs() < 1e-9, "{union}");
    }

    #[test]
    fn union_area_on_a_coarsened_extent() {
        // 6000x3000 extent exceeds the 2048² grid, so it is measured on 3x3-pixel cells; edges
        // on multiples of 3 keep the cells whole and the result exact.
        let polys = vec![sq(0.0, 0.0, 3000.0, 3000.0), sq(1500.0, 0.0, 6000.0, 3000.0)];
        let union = polygon_union_area_px(&polys, polygon_total_area_px(&polys), None, None, 0, 0, 10, 10);
        assert!((union - 6000.0 * 3000.0).abs() < 1e-3, "{union}");
    }

    #[test]
    fn union_area_single_part_uses_the_parts_area() {
        let one = vec![sq(0.0, 0.0, 30.0, 10.0)];
        assert_eq!(polygon_union_area_px(&one, 300.0, None, None, 0, 0, 10, 10), 300.0);
        assert_eq!(polygon_union_area_px(&[], 300.0, None, None, 0, 0, 10, 10), 300.0);
    }

    #[test]
    fn union_area_grid_stays_bounded_for_extreme_aspect_ratios() {
        // A 1e9 x 1 extent: the square-root scale alone would leave a 62.5M-cell grid. The strip is
        // thinner than one coarse cell, so the overlap is below clamped-coverage precision and the
        // result only has to stay within one part's area and the parts' sum.
        let polys = vec![sq(0.0, 0.0, 1e9, 1.0), sq(0.0, 0.5, 1e9, 1.0)];
        let union = polygon_union_area_px(&polys, 1.5e9, None, None, 0, 0, 10, 10);
        assert!((1e9 - 1.0..=1.5e9 + 1.0).contains(&union), "{union}");
    }

    #[test]
    fn union_area_folds_parts_a_turn_apart_on_a_periodic_grid() {
        // One pixel per degree: a turn is 360 columns.
        let p = Some(360.0);
        // [-20, -10] and [340, 350] are the same ground: 100 px, not 200.
        let same = vec![sq(-20.0, 10.0, -10.0, 20.0), sq(340.0, 10.0, 350.0, 20.0)];
        let union = polygon_union_area_px(&same, 200.0, p, None, 0, 0, 360, 30);
        assert!((union - 100.0).abs() < 1e-9, "{union}");
        // [-10, 10] and [350, 355] overlap on [-10, -5]: 200 px.
        let straddle = vec![sq(-10.0, 10.0, 10.0, 20.0), sq(350.0, 10.0, 355.0, 20.0)];
        let union = polygon_union_area_px(&straddle, 250.0, p, None, 0, 0, 360, 30);
        assert!((union - 200.0).abs() < 1e-9, "{union}");
        // Disjoint parts more than a turn apart in total extent stay disjoint: 200 px.
        let apart = vec![sq(-20.0, 10.0, -10.0, 20.0), sq(300.0, 10.0, 310.0, 20.0)];
        let union = polygon_union_area_px(&apart, 200.0, p, None, 0, 0, 360, 30);
        assert!((union - 200.0).abs() < 1e-9, "{union}");
        // Without a period the parts are measured as written.
        let union = polygon_union_area_px(&same, 200.0, None, None, 0, 0, 360, 30);
        assert!((union - 200.0).abs() < 1e-9, "{union}");
        // A fractional period is not folded.
        let union = polygon_union_area_px(&same, 200.0, Some(359.5), None, 0, 0, 360, 30);
        assert!((union - 200.0).abs() < 1e-9, "{union}");
    }

    #[test]
    fn union_area_folds_on_a_coarsened_turn() {
        // 0.01° pixels: a turn is 36,000 columns and the 36,000 x 200 grid is coarsened by a
        // divisor of 36,000. Parts [-20, -10]° and [340, 350]° are the same ground.
        let p = Some(36_000.0);
        let same = vec![sq(-2000.0, 0.0, -1000.0, 200.0), sq(34_000.0, 0.0, 35_000.0, 200.0)];
        let union = polygon_union_area_px(&same, 400_000.0, p, None, 0, 0, 36_000, 200);
        assert!((union - 200_000.0).abs() < 1e-3, "{union}");
    }

    #[test]
    fn lon_period_px_needs_a_geographic_unrotated_grid() {
        let aff = |a: f64, b: f64| Affine2D { a, b, c: 0.0, d: 0.0, e: -1.0, f: 0.0 };
        assert_eq!(lon_period_px(&aff(0.5, 0.0), true), Some(720.0));
        assert_eq!(lon_period_px(&aff(-0.5, 0.0), true), Some(720.0));
        assert_eq!(lon_period_px(&aff(0.5, 0.0), false), None);
        assert_eq!(lon_period_px(&aff(0.5, 0.1), true), None);
    }

    #[test]
    fn planar_parts_keep_one_unshifted_copy_per_part() {
        let a = sq(-10.0, 0.0, 10.0, 10.0);
        let a360 = sq(350.0, 0.0, 370.0, 10.0);
        let w360 = sq(340.0, 0.0, 350.0, 10.0);
        let mut planar = PlanarParts::new(3, None);
        // Straddling part: shifts [0, 360]; the unshifted copy is reused.
        planar.add(&[0.0, 360.0], &[a.clone(), a360.clone()], |_| unreachable!());
        // Same part again: an identical copy, so the union counts it once.
        planar.add(&[0.0, 360.0], &[a.clone(), a360], |_| unreachable!());
        // Part only reachable shifted: projected again without the shift.
        planar.add(&[360.0], &[w360], |s| {
            assert_eq!(s, 0.0);
            sq(-20.0, 0.0, -10.0, 10.0)
        });
        assert_eq!(planar.polys_px.len(), 3);
        assert!(!planar.coverage_matches());
        let union = polygon_union_area_px(&planar.polys_px, 500.0, None, None, 0, 0, 10, 10);
        assert!((union - 300.0).abs() < 1e-9, "{union}");

        let mut single = PlanarParts::new(1, None);
        single.add(&[0.0], &[a], |_| unreachable!());
        assert!(single.polys_px.is_empty());
        assert!(single.coverage_matches());
    }

    #[test]
    fn planar_parts_align_mixed_periodic_longitude_frames() {
        // On a 0..360° raster, [-20,-10]x[10,20] (shifted +360 -> [340,350]x[10,20]) and
        // [340,350]x[10,20] (unshifted) represent the exact same footprint. Their union must be
        // 100 px², not 200 px².
        let footprint = sq(340.0, 10.0, 350.0, 20.0);
        let mut planar = PlanarParts::new(2, None);
        planar.add(&[360.0], std::slice::from_ref(&footprint), |_| sq(-20.0, 10.0, -10.0, 20.0));
        planar.add(&[0.0], &[footprint], |_| unreachable!());
        assert_eq!(planar.polys_px.len(), 2);
        let union = polygon_union_area_px(&planar.polys_px, 200.0, None, None, 340, 10, 350, 20);
        assert!((union - 100.0).abs() < 1e-9, "expected 100.0, got {union}");
    }

    fn test_ifd(width: u32, height: u32, p2c: Affine2D) -> IfdMeta {
        cogzilla_tiff::fixture::IfdMetaBuilder::new(width, height)
            .pixel_to_crs(p2c)
            .build()
    }

    #[test]
    fn ring_lon_shifts_matches_cog_grids() {
        // 0..360 geographic raster (1° pixels)
        let p2c_0_360 = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 90.0,
        };
        let ifd_0_360 = test_ifd(360, 180, p2c_0_360);

        let west_ring = [(-120.0, 30.0), (-110.0, 30.0), (-110.0, 40.0), (-120.0, 40.0), (-120.0, 30.0)];
        assert_eq!(ring_lon_shifts(&west_ring, (0.0, 360.0)), vec![360.0]);
        assert_eq!(geo_ring_lon_shifts(&west_ring, &ifd_0_360, true), vec![360.0]);

        let prime_meridian_ring = [(-10.0, 10.0), (10.0, 10.0), (10.0, 20.0), (-10.0, 20.0), (-10.0, 10.0)];
        assert_eq!(ring_lon_shifts(&prime_meridian_ring, (0.0, 360.0)), vec![0.0, 360.0]);
        assert_eq!(geo_ring_lon_shifts(&prime_meridian_ring, &ifd_0_360, true), vec![0.0, 360.0]);

        // Projected CRS (EPSG:3857) always returns [0.0]
        let p2c_merc = Affine2D {
            a: 1000.0,
            b: 0.0,
            c: -100_000.0,
            d: 0.0,
            e: -1000.0,
            f: 100_000.0,
        };
        let ifd_merc = test_ifd(200, 200, p2c_merc);
        assert_eq!(geo_ring_lon_shifts(&west_ring, &ifd_merc, false), vec![0.0]);
    }

    #[test]
    fn densify_ring_lonlat_with_matches_cog_grids() {
        // 1. Projected Web Mercator grid (densify_lonlat = true)
        let p2c_merc = Affine2D {
            a: 1000.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1000.0,
            f: 6_000_000.0,
        };
        let c2p_merc = p2c_merc.invert().unwrap();
        let ring_merc = [(0.5, 45.0), (1.0, 45.0), (1.0, 45.5), (0.5, 45.5), (0.5, 45.0)];
        let cog_pts = densify_ring_lonlat_to_pixel(
            &ring_merc,
            &RingToPixelOpts {
                crs: &CrsModel::Epsg3857,
                crs_to_pixel: &c2p_merc,
                gcp_poly: None,
                is_geo_dataset: false,
                densify_lonlat: true,
                lon_shift_deg: 0.0,
                total_vertices_hint: ring_merc.len(),
            },
        );
        let closure_pts = densify_ring_lonlat_with(&ring_merc, true, ring_merc.len(), |lon, lat| {
            let (sx, sy) = CrsModel::Epsg3857.from_lonlat_deg(lon, lat);
            Some(c2p_merc.forward(sx, sy))
        });
        assert!(cog_pts.len() > ring_merc.len(), "projected ring should be densified");
        assert_eq!(cog_pts, closure_pts);

        // 2. Returning None from project_lonlat emits (NaN, NaN)
        let out_none = densify_ring_lonlat_with(&[(0.0, 0.0), (1.0, 0.0)], false, 2, |lon, _| {
            if lon > 0.5 { None } else { Some((1.0 + 1e-9, 2.0 - 1e-9)) }
        });
        assert_eq!(out_none[0], (1.0, 2.0));
        assert!(out_none[1].0.is_nan() && out_none[1].1.is_nan());
    }

    #[test]
    fn rasterize_all_touched_empty_oob_hole_and_bitset_parity() {
        let geo = CrsModel::Geographic;
        let bbox = [0.0, 0.0, 10.0, 10.0];

        // 1. Empty mask & zero dimensions
        let empty = PolygonMask::empty();
        assert_eq!(empty.rasterize_all_touched(4, 4, bbox, &geo), vec![false; 16]);
        assert_eq!(empty.rasterize_all_touched_bits(4, 4, bbox, &geo).1, 0);
        assert!(empty.rasterize_all_touched(0, 4, bbox, &geo).is_empty());
        assert!(empty.rasterize_all_touched(4, 0, bbox, &geo).is_empty());

        // 2. Out-of-bounds polygon leaves mask all false
        let (oob, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0], [20.0, 20.0]]]
        }))
        .unwrap();
        assert!(oob.rasterize_all_touched(10, 10, bbox, &geo).iter().all(|&b| !b));
        assert_eq!(oob.rasterize_all_touched_bits(10, 10, bbox, &geo).1, 0);

        // 3. Multi-ring polygon with hole: hole center is false, bitset matches bool mask bit-for-bit
        let (donut, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [
                [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
                [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
            ]
        }))
        .unwrap();
        let bools = donut.rasterize_all_touched(10, 10, bbox, &geo);
        let (bits, covered) = donut.rasterize_all_touched_bits(10, 10, bbox, &geo);
        // Center pixel (5, 5) is strictly inside the hole [3..7]x[3..7]
        assert!(!bools[5 * 10 + 5]);
        // Outer ring pixel (2, 2) is inside the donut
        assert!(bools[2 * 10 + 2]);
        assert_eq!(covered, bools.iter().filter(|&&b| b).count());
        for (i, &b) in bools.iter().enumerate() {
            let bit_set = (bits[i / 32] & (1u32 << (i % 32))) != 0;
            assert_eq!(bit_set, b, "bitset mismatch at pixel {i}");
        }
    }

    fn mask_from_geom(gtype: &str, coords: serde_json::Value) -> PolygonMask {
        PolygonMask::from_geojson(&serde_json::json!({ "type": gtype, "coordinates": coords }))
            .unwrap()
            .0
    }

    fn touched_cells(mask: &[bool], width: usize) -> Vec<(usize, usize)> {
        mask.iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some((i % width, i / width)))
            .collect()
    }

    #[test]
    fn rasterize_all_touched_wraps_antimeridian_lines_and_points() {
        let geo = CrsModel::Geographic;
        // [0, 360] geographic grid covering longitudes 200..260 (equivalent to -160..-100).
        let bbox_360 = [200.0, 20.0, 260.0, 50.0];
        let pt = mask_from_geom("Point", serde_json::json!([-120.0, 35.0]));
        let pt_mask = pt.rasterize_all_touched(60, 30, bbox_360, &geo);
        // lon=-120 + 360 = 240 => col 40; lat=35 => row 15
        assert!(pt_mask[15 * 60 + 40], "point at -120° must wrap onto 240° in [200, 260]");
        assert_eq!(pt_mask.iter().filter(|&&b| b).count(), 1);

        // Full-period [0, 360] grid: point at 0° must burn only col 0 (not both col 0 and col 359).
        let prime_pt = mask_from_geom("Point", serde_json::json!([0.0, 0.0]));
        let full_mask = prime_pt.rasterize_all_touched(360, 180, [0.0, -90.0, 360.0, 90.0], &geo);
        assert_eq!(touched_cells(&full_mask, 360), vec![(0, 90)]);

        // Horizontal line at lat=35.5° (row 14) from -150° to -110° => cols 10..=50.
        let line = mask_from_geom("LineString", serde_json::json!([[-150.0, 35.5], [-110.0, 35.5]]));
        let line_mask = line.rasterize_all_touched(60, 30, bbox_360, &geo);
        let expected: Vec<(usize, usize)> = (10..=50).map(|c| (c, 14)).collect();
        assert_eq!(touched_cells(&line_mask, 60), expected);
    }

    #[test]
    fn rasterize_all_touched_densifies_curved_crs_lines() {
        // Constant-latitude parallel (lat=70°, lon=-30..30) in North Polar Stereographic (EPSG:3413)
        // curves strongly; its projected midpoint (0°, 70°) must be touched.
        let polar = CrsModel::from_epsg(3413).unwrap();
        let (x0, y0) = polar.from_lonlat_deg(-30.0, 70.0);
        let (x1, y1) = polar.from_lonlat_deg(30.0, 70.0);
        let (xm, ym) = polar.from_lonlat_deg(0.0, 70.0);
        let min_x = x0.min(x1).min(xm) - 50_000.0;
        let max_x = x0.max(x1).max(xm) + 50_000.0;
        let min_y = y0.min(y1).min(ym) - 50_000.0;
        let max_y = y0.max(y1).max(ym) + 50_000.0;
        let (w, h) = (128, 128);
        let polar_bbox = [min_x, min_y, max_x, max_y];
        let arc = mask_from_geom("LineString", serde_json::json!([[-30.0, 70.0], [30.0, 70.0]]));
        let arc_mask = arc.rasterize_all_touched(w, h, polar_bbox, &polar);
        let proj = GridProjector::from_bbox(polar_bbox, w, h, &polar).unwrap();
        let (mc, mr) = proj.target_to_pixel(xm, ym);
        let (cc, cr) = (mc.floor() as usize, mr.floor() as usize);
        assert!(
            arc_mask[cr * w + cc],
            "densified curved-CRS line must touch projected midpoint pixel ({cc}, {cr})"
        );
    }
}

