//! Format-agnostic georeferencing vocabulary: GeoTIFF [`GeoKeys`], polynomial [`GcpPoly`] /
//! [`GcpFit`], RPC00B [`RpcCoeffs`], and geographic EPSG lookup shared across `cogzilla-proj`,
//! `cogzilla-tiff`, and downstream crates with zero external dependencies.

use crate::Affine2D;

/// Sorted list of geographic EPSG codes whose datum agrees with WGS84 to ~2 m (NAD83, ETRS89,
/// GDA94, etc., plus WGS84 `4326`). Shared with `cogzilla-proj::epsg_table`.
pub static WGS84_LIKE_GCS: &[u16] = &[
    3824, 3889, 4023, 4046, 4075, 4081, 4126, 4130, 4133, 4140, 4148, 4151,
    4152, 4163, 4166, 4167, 4170, 4171, 4173, 4176, 4180, 4189, 4190, 4258,
    4269, 4283, 4326, 4463, 4470, 4483, 4490, 4558, 4612, 4617, 4619, 4624,
    4627, 4640, 4659, 4661, 4667, 4669, 4670, 4674, 4686, 4687, 4693, 4694,
    4702, 4737, 4742, 4747, 4749, 4755, 4757, 4758, 4759, 4761, 4762, 4763,
    4764, 4765, 5013, 5246, 5252, 5264, 5324, 5340, 5354, 5360, 5365, 5371,
    5373, 5381, 5393, 5489, 5546, 5593, 5886, 6135, 6318, 6322, 6325, 6365,
    6668, 6706, 6783, 7035, 7037, 7039, 7041, 7073, 7084, 7086, 7088, 7133,
    7139, 7373, 7686, 7798, 7844, 7881, 7886, 8086, 8232, 8237, 8240, 8246,
    8249, 8252, 8255, 8427, 8431, 8545, 8685, 8699, 8818, 8860, 8888, 8900,
    8902, 8907, 8949, 8972, 8973, 8974, 8975, 8976, 8977, 8978, 8979, 8980,
    8981, 8982, 8983, 8984, 8985, 8986, 8987, 8988, 8989, 8990, 8991, 8992,
    8993, 8994, 8995, 8996, 8997, 8998, 8999, 9000, 9003, 9006, 9009, 9012,
    9014, 9017, 9019, 9053, 9054, 9055, 9056, 9057, 9059, 9060, 9061, 9062,
    9063, 9064, 9065, 9066, 9067, 9068, 9069, 9072, 9075, 9140, 9148, 9153,
    9184, 9294, 9309, 9333, 9380, 9470, 9702, 9755, 9777, 9779, 9782, 9784,
    9990, 10178, 10284, 10299, 10305, 10307, 10310, 10312, 10328, 10414, 10475, 10571,
    10606, 10639, 10671, 10673, 10690, 10725, 10739, 10762, 10781, 10785, 10791, 10800,
    10807, 10831, 10875, 10892, 10910, 10941, 10952, 10956, 10959, 10968, 11043, 20041,
    20046,
];

/// Sorted list of Helmert-shifted geographic EPSG codes emitted by the offline EPSG table
/// generator (`cogzilla-proj::epsg_extended_table::EXTENDED_GCS_TABLE`). Kept separate from
/// [`WGS84_LIKE_GCS`] because these datums are NOT WGS84-equivalent and require a Helmert shift.
pub const SHIFTED_GCS: &[u16] = &[
    4121, 4123, 4124, 4134, 4141, 4143, 4153, 4158, 4162, 4181, 4188, 4191,
    4193, 4194, 4195, 4196, 4200, 4207, 4216, 4229, 4237, 4242, 4246, 4266,
    4274, 4299, 4302, 4307, 4313, 4318, 4319, 4322, 4324, 4475, 4606, 4607,
    4611, 4614, 4622, 4625, 4629, 4633, 4638, 4641, 4644, 4662, 4666, 4673,
    4679, 4682, 4683, 4690, 4691, 4692, 4699, 4710, 4720, 4726, 4739, 4743,
    4750, 4754, 5228, 5561, 6207, 6311, 6892, 7683, 8351, 8428,
];

/// Returns `true` when `code` is a known geographic (degree-based) EPSG code supported by
/// cogzilla, including WGS84-equivalent datums (`4326`, NAD83, ETRS89, etc.), hand-picked
/// datum-shifted geographic CRSes (CH1903 `4149`/`4150`, NAD27 `4267`, OSGB36 `4277`,
/// Amersfoort `4289`), and the generated [`SHIFTED_GCS`] table.
#[inline]
pub fn is_geographic_epsg(code: u16) -> bool {
    matches!(code, 4326 | 4979 | 4149 | 4150 | 4267 | 4277 | 4289)
        || WGS84_LIKE_GCS.binary_search(&code).is_ok()
        || SHIFTED_GCS.binary_search(&code).is_ok()
}

/// Raw GeoTIFF GeoKeys extracted from IFD 0 for closed-form CRS construction.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GeoKeys {
    pub model_type: Option<u16>,
    pub raster_type: Option<u16>,
    pub geographic_type: Option<u16>,
    /// VerticalGeoKey (4096), including the 3D geographic CRS for ellipsoidal height.
    pub vertical_type: Option<u16>,
    /// VerticalUnitsGeoKey (4099): 9001 metre, 9002 foot, 9003 US survey foot.
    pub vertical_units: Option<u16>,
    pub projected_cs_type: Option<u16>,
    /// ProjectionGeoKey (3074); `32767` is user-defined.
    pub projection_code: Option<u16>,
    pub proj_coord_trans: Option<u16>,
    pub proj_linear_units: Option<u16>,
    pub semi_major_axis: Option<f64>,
    /// GeogSemiMinorAxisGeoKey (2058).
    pub semi_minor_axis: Option<f64>,
    pub inv_flattening: Option<f64>,
    pub std_parallel_1: Option<f64>,
    pub std_parallel_2: Option<f64>,
    pub nat_origin_long: Option<f64>,
    pub nat_origin_lat: Option<f64>,
    pub false_easting: Option<f64>,
    pub false_northing: Option<f64>,
    pub center_long: Option<f64>,
    pub center_lat: Option<f64>,
    pub scale_at_nat_origin: Option<f64>,
    /// GeogGeodeticDatumGeoKey (2050).
    pub geodetic_datum: Option<u16>,
    /// GeogPrimeMeridianGeoKey (2051); 8901 is Greenwich.
    pub prime_meridian: Option<u16>,
    /// GeogPrimeMeridianLongGeoKey (2061); 0.0 is Greenwich.
    pub prime_meridian_long: Option<f64>,
    /// GeogAngularUnitsGeoKey (2054); 9102 is degrees.
    pub geog_angular_units: Option<u16>,
    /// GeogEllipsoidGeoKey (2056); 7019 is GRS80, 7030 is WGS84.
    pub ellipsoid: Option<u16>,
    /// ProjFalseOriginLongGeoKey (3084) and ProjFalseOriginLatGeoKey (3085).
    pub false_origin_long: Option<f64>,
    pub false_origin_lat: Option<f64>,
    /// ProjFalseOriginEastingGeoKey (3086) and ProjFalseOriginNorthingGeoKey (3087).
    pub false_origin_easting: Option<f64>,
    pub false_origin_northing: Option<f64>,
    /// ProjCenterEastingGeoKey (3090) and ProjCenterNorthingGeoKey (3091).
    pub center_easting: Option<f64>,
    pub center_northing: Option<f64>,
    /// ProjScaleAtCenterGeoKey (3093).
    pub scale_at_center: Option<f64>,
    /// ProjAzimuthAngleGeoKey (3094).
    pub azimuth_angle: Option<f64>,
    /// ProjStraightVertPoleLongGeoKey (3095): the central meridian of a polar stereographic.
    pub straight_vert_pole_long: Option<f64>,
    /// ProjRectifiedGridAngleGeoKey (3096).
    pub rectified_grid_angle: Option<f64>,
    /// GTCitationGeoKey (1026), decoded from GeoAsciiParamsTag (34737).
    pub gt_citation: Option<String>,
    /// PCSCitationGeoKey (3073), decoded from GeoAsciiParamsTag (34737).
    /// GDAL writes `ESRI PE String = PROJCS[...]` here for projections without
    /// a GeoTIFF EPSG code or CT transform method (such as `ESRI:54009` World Mollweide).
    pub pcs_citation: Option<String>,
}

/// Maximum pixel residual (in pixels) below which a GCP set is represented as an exact
/// `Affine2D` with zero runtime polynomial overhead.
const AFFINE_RESIDUAL_THRESHOLD_PX: f64 = 0.05;

/// Normalized 2D polynomial warp (order 1, 2, or 3) fitted to Ground Control Points (GCPs).
///
/// Monomial basis (up to 10 terms for order 3):
/// `1, u, v, u^2, u*v, v^2, u^3, u^2*v, u*v^2, v^3`
#[derive(Debug, Clone, PartialEq)]
pub struct GcpPoly {
    pub order: u8,
    // Forward: pixel (col, row) -> CRS (x, y)
    pub u_mean: f64,
    pub u_scale: f64,
    pub v_mean: f64,
    pub v_scale: f64,
    pub fwd_x: [f64; 10],
    pub fwd_y: [f64; 10],
    // Inverse: CRS (x, y) -> pixel (col, row)
    pub x_mean: f64,
    pub x_scale: f64,
    pub y_mean: f64,
    pub y_scale: f64,
    pub inv_c: [f64; 10],
    pub inv_r: [f64; 10],
}

/// Result of fitting GCPs from TIFF `ModelTiepointTag` (33922) or equivalent 6-tuples.
#[derive(Debug, Clone)]
pub struct GcpFit {
    /// Best-fit order-1 affine (exact when `poly.is_none()`, approximate for resolution/overview
    /// selection when `poly.is_some()`).
    pub affine: Affine2D,
    /// `None` when the affine residual is `< 0.05 px` (zero overhead on hot loops);
    /// `Some(GcpPoly)` when an order-2 or order-3 polynomial warp is needed.
    pub poly: Option<GcpPoly>,
    /// Maximum pixel residual `hypot(pred_col - col, pred_row - row)` across all GCPs.
    pub residual_px: f64,
}

#[inline(always)]
fn term_count(order: u8) -> usize {
    match order {
        1 => 3,
        2 => 6,
        _ => 10,
    }
}

#[inline(always)]
fn eval_basis(u: f64, v: f64, order: u8) -> [f64; 10] {
    let mut b = [0.0f64; 10];
    b[0] = 1.0;
    b[1] = u;
    b[2] = v;
    if order >= 2 {
        let u2 = u * u;
        let uv = u * v;
        let v2 = v * v;
        b[3] = u2;
        b[4] = uv;
        b[5] = v2;
        if order >= 3 {
            b[6] = u2 * u;
            b[7] = u2 * v;
            b[8] = u * v2;
            b[9] = v2 * v;
        }
    }
    b
}

#[inline(always)]
fn dot_terms(coefs: &[f64; 10], basis: &[f64; 10], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += coefs[i] * basis[i];
    }
    sum
}

/// Derivatives with respect to the normalized polynomial inputs.
fn gradient(c: &[f64; 10], u: f64, v: f64, order: u8) -> (f64, f64) {
    let (mut du, mut dv) = (c[1], c[2]);
    if order >= 2 {
        du += 2.0 * c[3] * u + c[4] * v;
        dv += c[4] * u + 2.0 * c[5] * v;
    }
    if order >= 3 {
        du += 3.0 * c[6] * u * u + 2.0 * c[7] * u * v + c[8] * v * v;
        dv += c[7] * u * u + 2.0 * c[8] * u * v + 3.0 * c[9] * v * v;
    }
    (du, dv)
}

impl GcpPoly {
    /// Evaluate forward: pixel `(col, row)` -> CRS `(x, y)`.
    #[inline(always)]
    pub fn pixel_to_crs(&self, col: f64, row: f64) -> (f64, f64) {
        let u = (col - self.u_mean) / self.u_scale;
        let v = (row - self.v_mean) / self.v_scale;
        let b = eval_basis(u, v, self.order);
        let n = term_count(self.order);
        (dot_terms(&self.fwd_x, &b, n), dot_terms(&self.fwd_y, &b, n))
    }

    /// Refine the reverse fit against the forward map, keeping the best estimate if the
    /// local Jacobian is singular or a Newton step fails to reduce the residual.
    pub fn crs_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        let xn = (x - self.x_mean) / self.x_scale;
        let yn = (y - self.y_mean) / self.y_scale;
        let b = eval_basis(xn, yn, self.order);
        let n = term_count(self.order);
        let mut pixel = (dot_terms(&self.inv_c, &b, n), dot_terms(&self.inv_r, &b, n));
        let mut projected = self.pixel_to_crs(pixel.0, pixel.1);
        for _ in 0..10 {
            let (dx, dy) = (x - projected.0, y - projected.1);
            if dx == 0.0 && dy == 0.0 {
                break;
            }
            let u = (pixel.0 - self.u_mean) / self.u_scale;
            let v = (pixel.1 - self.v_mean) / self.v_scale;
            let (xu, xv) = gradient(&self.fwd_x, u, v, self.order);
            let (yu, yv) = gradient(&self.fwd_y, u, v, self.order);
            let det = xu * yv - xv * yu;
            if det == 0.0 || !det.is_finite() {
                break;
            }
            let col = pixel.0 + (yv * dx - xv * dy) / det * self.u_scale;
            let row = pixel.1 + (xu * dy - yu * dx) / det * self.v_scale;
            let next = self.pixel_to_crs(col, row);
            if (x - next.0).hypot(y - next.1) < dx.hypot(dy) {
                pixel = (col, row);
                projected = next;
            } else {
                break;
            }
        }
        pixel
    }

    /// Scale this polynomial from full-resolution pixel coordinates to an overview IFD where
    /// `col_full = col_ov * scale_x` and `row_full = row_ov * scale_y`.
    pub fn scaled_for_overview(&self, scale_x: f64, scale_y: f64) -> Self {
        let mut out = self.clone();
        out.u_mean /= scale_x;
        out.u_scale /= scale_x;
        out.v_mean /= scale_y;
        out.v_scale /= scale_y;
        let inv_sx = 1.0 / scale_x;
        let inv_sy = 1.0 / scale_y;
        for c in &mut out.inv_c {
            *c *= inv_sx;
        }
        for r in &mut out.inv_r {
            *r *= inv_sy;
        }
        out
    }
}

fn solve_linear(n: usize, a_in: &[[f64; 10]; 10], b_in: &[f64; 10]) -> Option<[f64; 10]> {
    let mut a = *a_in;
    let mut b = *b_in;

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().take(n).skip(col + 1) {
            let v = row[col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val < 1e-12 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; 10];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n {
            s -= a[r][c] * x[c];
        }
        let val = s / a[r][r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}

fn mean_scale(vals: impl Iterator<Item = f64> + Clone) -> Option<(f64, f64)> {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for v in vals.clone() {
        if !v.is_finite() {
            return None;
        }
        sum += v;
        cnt += 1;
    }
    if cnt == 0 {
        return None;
    }
    let mean = sum / (cnt as f64);
    let mut max_dev = 0.0f64;
    for v in vals {
        max_dev = max_dev.max((v - mean).abs());
    }
    let scale = if max_dev > 1e-12 { max_dev } else { 1.0 };
    Some((mean, scale))
}

type PolyPairFit = (f64, f64, f64, f64, [f64; 10], [f64; 10]);

fn fit_poly_pair(
    pts: &[(f64, f64, f64, f64)],
    order: u8,
) -> Option<PolyPairFit> {
    let n = term_count(order);
    if pts.len() < n {
        return None;
    }
    let (mx, sx) = mean_scale(pts.iter().map(|p| p.0))?;
    let (my, sy) = mean_scale(pts.iter().map(|p| p.1))?;

    let mut ata = [[0.0f64; 10]; 10];
    let mut atbx = [0.0f64; 10];
    let mut atby = [0.0f64; 10];

    for &(ix, iy, ox, oy) in pts {
        let u = (ix - mx) / sx;
        let v = (iy - my) / sy;
        let b = eval_basis(u, v, order);
        for r in 0..n {
            let br = b[r];
            atbx[r] += br * ox;
            atby[r] += br * oy;
            for c in r..n {
                ata[r][c] += br * b[c];
            }
        }
    }
    for r in 0..n {
        for c in 0..r {
            ata[r][c] = ata[c][r];
        }
    }

    let cx = solve_linear(n, &ata, &atbx)?;
    let cy = solve_linear(n, &ata, &atby)?;
    Some((mx, sx, my, sy, cx, cy))
}

/// Fit an affine (or order 2–3 polynomial when residuals exceed 0.05 px) to TIFF `ModelTiepointTag`
/// 6-tuples `(col, row, z_px, x, y, z)`.
pub fn fit_gcps(tiepoints: &[f64], pixel_is_point: bool) -> Option<GcpFit> {
    let (records, remainder) = tiepoints.as_chunks::<6>();
    let n_gcps = records.len();
    if !remainder.is_empty() || n_gcps < 3 {
        return None;
    }
    let shift = if pixel_is_point { 0.5 } else { 0.0 };
    let mut fwd_pts = Vec::with_capacity(n_gcps);
    let mut inv_pts = Vec::with_capacity(n_gcps);
    for &[col, row, _, x, y, _] in records {
        let col = col + shift;
        let row = row + shift;
        if !col.is_finite() || !row.is_finite() || !x.is_finite() || !y.is_finite() {
            return None;
        }
        fwd_pts.push((col, row, x, y));
        inv_pts.push((x, y, col, row));
    }

    let (u_mean, u_scale, v_mean, v_scale, fx, fy) = fit_poly_pair(&fwd_pts, 1)?;
    let a = fx[1] / u_scale;
    let b = fx[2] / v_scale;
    let c = fx[0] - a * u_mean - b * v_mean;
    let d = fy[1] / u_scale;
    let e = fy[2] / v_scale;
    let f = fy[0] - d * u_mean - e * v_mean;
    let affine = Affine2D { a, b, c, d, e, f };
    let inv_affine = affine.invert()?;

    let mut affine_max_err = 0.0f64;
    for &(col, row, x, y) in &fwd_pts {
        let (pc, pr) = inv_affine.forward(x, y);
        affine_max_err = affine_max_err.max((pc - col).hypot(pr - row));
    }

    if affine_max_err < AFFINE_RESIDUAL_THRESHOLD_PX || n_gcps < 6 {
        return Some(GcpFit {
            affine,
            poly: None,
            residual_px: affine_max_err,
        });
    }

    let max_order = if n_gcps >= 10 { 3u8 } else { 2u8 };
    for order in (2..=max_order).rev() {
        if let (
            Some((um, us, vm, vs, fwd_x, fwd_y)),
            Some((xm, xs, ym, ys, inv_c, inv_r)),
        ) = (fit_poly_pair(&fwd_pts, order), fit_poly_pair(&inv_pts, order))
        {
            let poly = GcpPoly {
                order,
                u_mean: um,
                u_scale: us,
                v_mean: vm,
                v_scale: vs,
                fwd_x,
                fwd_y,
                x_mean: xm,
                x_scale: xs,
                y_mean: ym,
                y_scale: ys,
                inv_c,
                inv_r,
            };
            let mut poly_max_err = 0.0f64;
            for &(col, row, x, y) in &fwd_pts {
                let (pc, pr) = poly.crs_to_pixel(x, y);
                poly_max_err = poly_max_err.max((pc - col).hypot(pr - row));
            }
            if poly_max_err < affine_max_err {
                return Some(GcpFit {
                    affine,
                    poly: Some(poly),
                    residual_px: poly_max_err,
                });
            }
        }
    }

    Some(GcpFit {
        affine,
        poly: None,
        residual_px: affine_max_err,
    })
}

/// RPC00B rational polynomial camera model coefficients (GeoTIFF Tag 50844 / GDAL `RPC` domain / `.RPB`).
///
/// Maps WGS84 geodetic coordinates `(lon_deg, lat_deg, height_m)` (EPSG:4979) to IFD-0
/// image coordinates `(samp, line)` where `(0.0, 0.0)` is the center of the top-left pixel
/// `(0, 0)` unless `pixel_is_area` is `true` (GDAL `RPC_PIXEL_IS_AREA=YES`).
#[derive(Debug, Clone, PartialEq)]
pub struct RpcCoeffs {
    pub err_bias: f64,
    pub err_rand: f64,
    pub line_off: f64,
    pub samp_off: f64,
    pub lat_off: f64,
    pub long_off: f64,
    pub height_off: f64,
    pub line_scale: f64,
    pub samp_scale: f64,
    pub lat_scale: f64,
    pub long_scale: f64,
    pub height_scale: f64,
    pub line_num_coeff: [f64; 20],
    pub line_den_coeff: [f64; 20],
    pub samp_num_coeff: [f64; 20],
    pub samp_den_coeff: [f64; 20],
    pub pixel_is_area: bool,
}

impl RpcCoeffs {
    /// Validate that all coefficients and offsets are finite, all five scales are non-zero,
    /// neither denominator polynomial is identically zero, and the nominal tangent affine is invertible.
    pub fn is_valid(&self) -> bool {
        let scalars = [
            self.err_bias,
            self.err_rand,
            self.line_off,
            self.samp_off,
            self.lat_off,
            self.long_off,
            self.height_off,
            self.line_scale,
            self.samp_scale,
            self.lat_scale,
            self.long_scale,
            self.height_scale,
        ];
        if !scalars.iter().all(|v| v.is_finite()) {
            return false;
        }
        if self.line_scale == 0.0
            || self.samp_scale == 0.0
            || self.lat_scale == 0.0
            || self.long_scale == 0.0
            || self.height_scale == 0.0
        {
            return false;
        }
        if !self.line_num_coeff.iter().all(|v| v.is_finite())
            || !self.line_den_coeff.iter().all(|v| v.is_finite())
            || !self.samp_num_coeff.iter().all(|v| v.is_finite())
            || !self.samp_den_coeff.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let line_den_nz = self.line_den_coeff.iter().any(|&v| v != 0.0);
        let samp_den_nz = self.samp_den_coeff.iter().any(|&v| v != 0.0);
        if !line_den_nz || !samp_den_nz {
            return false;
        }
        self.nominal_tangent_affine().is_some()
    }

    /// Compute a 1st-order tangent [`Affine2D`] mapping IFD-0 pixel-corner `(col, row)` -> `(lon, lat)`
    /// around `(LONG_OFF, LAT_OFF, HEIGHT_OFF)` for overview GSD estimation.
    pub fn nominal_tangent_affine(&self) -> Option<Affine2D> {
        let dl0 = self.line_den_coeff[0];
        let ds0 = self.samp_den_coeff[0];
        if !dl0.is_finite() || !ds0.is_finite() || dl0.abs() < 1e-12 || ds0.abs() < 1e-12 {
            return None;
        }
        let nl0 = self.line_num_coeff[0];
        let ns0 = self.samp_num_coeff[0];

        let dcn_dl = (self.samp_num_coeff[1] * ds0 - ns0 * self.samp_den_coeff[1]) / (ds0 * ds0);
        let dcn_dp = (self.samp_num_coeff[2] * ds0 - ns0 * self.samp_den_coeff[2]) / (ds0 * ds0);
        let drn_dl = (self.line_num_coeff[1] * dl0 - nl0 * self.line_den_coeff[1]) / (dl0 * dl0);
        let drn_dp = (self.line_num_coeff[2] * dl0 - nl0 * self.line_den_coeff[2]) / (dl0 * dl0);

        let ds_dlon = dcn_dl * (self.samp_scale / self.long_scale);
        let ds_dlat = dcn_dp * (self.samp_scale / self.lat_scale);
        let dl_dlon = drn_dl * (self.line_scale / self.long_scale);
        let dl_dlat = drn_dp * (self.line_scale / self.lat_scale);

        let det = ds_dlon * dl_dlat - ds_dlat * dl_dlon;
        if !det.is_finite() || det.abs() < 1e-18 {
            return None;
        }

        let a = dl_dlat / det;
        let b = -ds_dlat / det;
        let d = -dl_dlon / det;
        let e = ds_dlon / det;

        let samp0 = self.samp_off + self.samp_scale * (ns0 / ds0);
        let line0 = self.line_off + self.line_scale * (nl0 / dl0);
        let off_shift = if self.pixel_is_area { 0.0 } else { 0.5 };
        let col0 = samp0 + off_shift;
        let row0 = line0 + off_shift;
        let c = self.long_off - a * col0 - b * row0;
        let f = self.lat_off - d * col0 - e * row0;
        let aff = Affine2D { a, b, c, d, e, f };
        if [a, b, c, d, e, f].iter().all(|v| v.is_finite()) && aff.invert().is_some() {
            Some(aff)
        } else {
            None
        }
    }

    /// Nominal full-resolution ground sample distance `(rx_deg, ry_deg)` in degrees/pixel.
    pub fn nominal_deg_per_px(&self) -> Option<(f64, f64)> {
        let aff = self.nominal_tangent_affine()?;
        Some((aff.a.hypot(aff.d), aff.b.hypot(aff.e)))
    }
}

#[cfg(test)]
mod tests;
