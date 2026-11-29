//! Pure-Rust `#![forbid(unsafe_code)]` $O(N)$ Chebyshev-ring `XDraw` geodesic viewshed kernel.
//!
//! Evaluates line-of-sight visibility, minimum visible AGL deficit (`agl_deficit` / `min_agl`),
//! and obstructing horizon elevation angles (`horizon_angle`) over row-major DEM elevation slices
//! with true ground metric spacing `(dx_m, dy_m)`, ellipsoidal Earth curvature & atmospheric
//! refraction `(1 - refraction_k) / (2 * gaussian_radius_m)`, azimuthal sector filtering, and
//! `NaN`-transparent ray marching.

use std::f64::consts::PI;

/// Default terrestrial/RF atmospheric refraction coefficient (`1 - k = 0.87`).
/// Note: GDAL's `-cc` curvature coefficient equals `1.0 - refraction_k` (e.g. `-cc 0.85714` <-> `k = 1/7`).
pub const DEFAULT_REFRACTION_K: f64 = 0.13;

/// Output raster semantic mode for [`compute_viewshed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewshedMode {
    /// Binary visibility mask (`1.0` visible, `0.0` occluded, `NaN` outside radius/sector/nodata).
    #[default]
    Binary,
    /// Minimum additional height above ground (`>= 0.0` m) required for a target to be visible (`0.0` where already visible).
    AglDeficit,
    /// Cumulative maximum obstructing horizon elevation angle in degrees along the observer radial.
    HorizonAngle,
}

impl ViewshedMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "binary" => Some(Self::Binary),
            "agl_deficit" | "min_agl" => Some(Self::AglDeficit),
            "horizon_angle" => Some(Self::HorizonAngle),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::AglDeficit => "agl_deficit",
            Self::HorizonAngle => "horizon_angle",
        }
    }
}

/// Errors returned by [`compute_viewshed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewshedError {
    InvalidConfig(String),
    ObserverOutOfBounds,
    ObserverOnNodata,
}

impl std::fmt::Display for ViewshedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "{msg}"),
            Self::ObserverOutOfBounds => write!(f, "observer lies outside dataset bounds"),
            Self::ObserverOnNodata => {
                write!(f, "observer cell is nodata/NaN (specify observer_elevation_m to override)")
            }
        }
    }
}

impl std::error::Error for ViewshedError {}

/// Input parameters for [`compute_viewshed`].
#[derive(Debug, Clone, Copy)]
pub struct ViewshedParams {
    pub width: usize,
    pub height: usize,
    pub obs_col: usize,
    pub obs_row: usize,
    /// Positive ground pixel spacing along X (columns) in metres.
    pub dx_m: f64,
    /// Positive ground pixel spacing along Y (rows) in metres.
    pub dy_m: f64,
    pub observer_height_m: f64,
    pub target_height_m: f64,
    /// Optional explicit elevation override (m) for the observer ground elevation.
    pub observer_elevation_m: Option<f64>,
    pub max_radius_m: f64,
    /// Optional `[start_deg, end_deg]` clockwise from North in `[0, 360]` (supports wrap across 0°/360°).
    pub azimuth_range: Option<[f64; 2]>,
    /// Atmospheric refraction coefficient `k` (default `0.13`, effective curvature factor `1 - k`).
    pub refraction_k: f64,
    /// WGS84 local Gaussian radius `R_local(lat)` in metres (`f64::INFINITY` disables curvature drop).
    pub gaussian_radius_m: f64,
    pub mode: ViewshedMode,
}

/// Output buffer and summary telemetry from [`compute_viewshed`].
#[derive(Debug, Clone)]
pub struct ViewshedOutput {
    pub width: usize,
    pub height: usize,
    pub mode: ViewshedMode,
    /// Row-major `width * height` values (`f32::NAN` where `!valid_mask[i]`).
    pub values: Vec<f32>,
    /// Row-major `width * height` validity mask (`true` iff within radius, azimuth sector, and finite DEM).
    pub valid_mask: Vec<bool>,
    pub visible_cells: usize,
    pub evaluated_cells: usize,
    pub observer_ground_elevation_m: f64,
}

#[derive(Clone, Copy)]
enum AzimuthFilter {
    Full,
    Range { start_deg: f64, end_deg: f64, wraps: bool },
}

impl AzimuthFilter {
    fn from_opt(range: Option<[f64; 2]>) -> Result<Self, ViewshedError> {
        let Some([s, e]) = range else {
            return Ok(Self::Full);
        };
        if !s.is_finite() || !e.is_finite() || s < 0.0 || s > 360.0 || e < 0.0 || e > 360.0 {
            return Err(ViewshedError::InvalidConfig(format!(
                "azimuth_range [{s}, {e}] must contain finite degrees in [0, 360]"
            )));
        }
        if (s - e).abs() < 1e-9 {
            return Err(ViewshedError::InvalidConfig(
                "azimuth_range start and end must differ".into(),
            ));
        }
        if (s - 0.0).abs() < 1e-9 && (e - 360.0).abs() < 1e-9 {
            return Ok(Self::Full);
        }
        let s_norm = s.rem_euclid(360.0);
        let e_norm = e.rem_euclid(360.0);
        if (s_norm - e_norm).abs() < 1e-9 {
            return Ok(Self::Full);
        }
        Ok(Self::Range {
            start_deg: s_norm,
            end_deg: e_norm,
            wraps: s_norm > e_norm,
        })
    }

    #[inline(always)]
    fn contains(self, dx_m: f64, dy_m: f64) -> bool {
        match self {
            Self::Full => true,
            Self::Range {
                start_deg,
                end_deg,
                wraps,
            } => {
                // Clockwise from North (+dy_m): atan2(east, north)
                let az = dx_m.atan2(dy_m) * (180.0 / PI);
                let az_deg = if az < 0.0 { az + 360.0 } else { az };
                if wraps {
                    az_deg >= start_deg || az_deg <= end_deg
                } else {
                    az_deg >= start_deg && az_deg <= end_deg
                }
            }
        }
    }
}

#[inline(always)]
fn interp_horizon(s1: f64, s2: f64, w1: f64, w2: f64) -> f64 {
    if w1 <= 0.0 {
        return s2;
    }
    if w2 <= 0.0 {
        return s1;
    }
    match (s1.is_finite(), s2.is_finite()) {
        (true, true) => w1 * s1 + w2 * s2,
        (true, false) => s1,
        (false, true) => s2,
        (false, false) => f64::NEG_INFINITY,
    }
}

/// Compute an $O(N)$ Chebyshev-ring `XDraw` geodesic viewshed over a row-major DEM grid.
pub fn compute_viewshed(dem: &[f32], params: &ViewshedParams) -> Result<ViewshedOutput, ViewshedError> {
    let w = params.width;
    let h = params.height;
    let n_cells = w.checked_mul(h).ok_or_else(|| {
        ViewshedError::InvalidConfig("viewshed grid dimensions overflow usize".into())
    })?;
    if w < 2 || h < 2 || dem.len() != n_cells {
        return Err(ViewshedError::InvalidConfig(format!(
            "invalid DEM dimensions {w}x{h} for {} samples",
            dem.len()
        )));
    }
    if params.obs_col >= w || params.obs_row >= h {
        return Err(ViewshedError::ObserverOutOfBounds);
    }
    if !params.dx_m.is_finite()
        || !params.dy_m.is_finite()
        || params.dx_m <= 0.0
        || params.dy_m <= 0.0
    {
        return Err(ViewshedError::InvalidConfig(
            "viewshed pixel spacing dx_m and dy_m must be finite and > 0".into(),
        ));
    }
    if !params.max_radius_m.is_finite() || params.max_radius_m <= 0.0 {
        return Err(ViewshedError::InvalidConfig(
            "max_radius_m must be finite and > 0".into(),
        ));
    }
    if !params.observer_height_m.is_finite()
        || !params.target_height_m.is_finite()
        || !params.refraction_k.is_finite()
        || params.gaussian_radius_m <= 0.0
    {
        return Err(ViewshedError::InvalidConfig(
            "observer_height_m, target_height_m, refraction_k, and gaussian_radius_m must be valid"
                .into(),
        ));
    }
    let az_filter = AzimuthFilter::from_opt(params.azimuth_range)?;

    let ox = params.obs_col;
    let oy = params.obs_row;
    let obs_idx = oy * w + ox;
    let obs_dem = f64::from(dem[obs_idx]);
    let obs_ground_z = match params.observer_elevation_m {
        Some(z) => {
            if !z.is_finite() {
                return Err(ViewshedError::InvalidConfig(
                    "observer_elevation_m must be finite".into(),
                ));
            }
            z
        }
        None => {
            if !obs_dem.is_finite() {
                return Err(ViewshedError::ObserverOnNodata);
            }
            obs_dem
        }
    };

    let z_obs = obs_ground_z + params.observer_height_m;
    let target_h = params.target_height_m;
    let curv_coeff = if params.gaussian_radius_m.is_finite() {
        (1.0 - params.refraction_k) / (2.0 * params.gaussian_radius_m)
    } else {
        0.0
    };
    let r_max = params.max_radius_m;
    let r_max_sq = r_max * r_max;

    let mut values = vec![f32::NAN; n_cells];
    let mut valid_mask = vec![false; n_cells];
    let mut horizon_slope = vec![f64::NEG_INFINITY; n_cells];

    // Ring 0: observer cell itself
    valid_mask[obs_idx] = true;
    values[obs_idx] = match params.mode {
        ViewshedMode::Binary => 1.0,
        ViewshedMode::AglDeficit => 0.0,
        ViewshedMode::HorizonAngle => 0.0,
    };
    let mut visible_cells = 1usize;
    let mut evaluated_cells = 1usize;

    let max_ring_grid = ox
        .max(w - 1 - ox)
        .max(oy.max(h - 1 - oy));
    let min_step_m = params.dx_m.min(params.dy_m);
    let max_ring_rad = (r_max / min_step_m).ceil() as usize + 1;
    let max_ring = max_ring_grid.min(max_ring_rad);

    let dx_m_step = params.dx_m;
    let dy_m_step = params.dy_m;
    let w_isize = w as isize;
    let h_isize = h as isize;
    let ox_i = ox as isize;
    let oy_i = oy as isize;
    let mode = params.mode;

    // Evaluate one cell `(dx_i, dy_i)` where `dy_i` is North-positive (`row = oy - dy_i`).
    let mut eval_cell = |dx_i: isize, dy_i: isize, ring: isize| {
        let col_i = ox_i + dx_i;
        let row_i = oy_i - dy_i;
        if col_i < 0 || col_i >= w_isize || row_i < 0 || row_i >= h_isize {
            return;
        }
        let x_m = (dx_i as f64) * dx_m_step;
        let y_m = (dy_i as f64) * dy_m_step;
        let s_sq = x_m * x_m + y_m * y_m;
        if s_sq > r_max_sq {
            return;
        }
        let s = s_sq.sqrt();
        let idx = (row_i as usize) * w + (col_i as usize);

        // Locate two bracketing parents on Chebyshev ring `ring - 1`.
        let ring_f = ring as f64;
        let (p1_dx, p1_dy, p2_dx, p2_dy, w1, w2) = if dx_i.abs() == ring {
            let sx = dx_i.signum();
            let ay = dy_i.abs();
            let sy = dy_i.signum();
            let w2 = (ay as f64) / ring_f;
            let w1 = 1.0 - w2;
            let pdx = dx_i - sx;
            // Clamp p1's dy inside ring-1 when ay == ring (w1 == 0.0 anyway).
            let p1y = if ay == ring { (ay - 1) * sy } else { dy_i };
            let p2y = if ay > 0 { (ay - 1) * sy } else { 0 };
            (pdx, p1y, pdx, p2y, w1, w2)
        } else {
            let sy = dy_i.signum();
            let ax = dx_i.abs();
            let sx = dx_i.signum();
            let w2 = (ax as f64) / ring_f;
            let w1 = 1.0 - w2;
            let pdy = dy_i - sy;
            let p2x = if ax > 0 { (ax - 1) * sx } else { 0 };
            (dx_i, pdy, p2x, pdy, w1, w2)
        };

        let p1_idx = ((oy_i - p1_dy) as usize) * w + ((ox_i + p1_dx) as usize);
        let p2_idx = ((oy_i - p2_dy) as usize) * w + ((ox_i + p2_dx) as usize);
        let s_hor = interp_horizon(horizon_slope[p1_idx], horizon_slope[p2_idx], w1, w2);

        let z_cell = f64::from(dem[idx]);
        if !z_cell.is_finite() {
            // NaN/nodata cells do not occlude terrain behind them; pass incoming horizon through.
            horizon_slope[idx] = s_hor;
            return;
        }

        let curv_drop = s_sq * curv_coeff;
        let z_eff = z_cell - curv_drop;
        let slope_terrain = (z_eff - z_obs) / s;
        let new_hor = s_hor.max(slope_terrain);
        horizon_slope[idx] = new_hor;

        if !az_filter.contains(x_m, y_m) {
            return;
        }

        let z_ray = if s_hor.is_finite() {
            z_obs + s_hor * s + curv_drop
        } else {
            f64::NEG_INFINITY
        };
        let deficit = z_ray - (z_cell + target_h);
        let is_vis = deficit <= 0.0;

        valid_mask[idx] = true;
        evaluated_cells += 1;
        if is_vis {
            visible_cells += 1;
        }

        values[idx] = match mode {
            ViewshedMode::Binary => {
                if is_vis {
                    1.0
                } else {
                    0.0
                }
            }
            ViewshedMode::AglDeficit => deficit.max(0.0) as f32,
            ViewshedMode::HorizonAngle => new_hor.atan().to_degrees() as f32,
        };
    };

    for ring_u in 1..=max_ring {
        let r = ring_u as isize;
        // 4 straight edges excluding corners
        for d in -(r - 1)..=(r - 1) {
            eval_cell(r, d, r);
            eval_cell(-r, d, r);
            eval_cell(d, r, r);
            eval_cell(d, -r, r);
        }
        // 4 diagonal corners
        eval_cell(r, r, r);
        eval_cell(-r, r, r);
        eval_cell(r, -r, r);
        eval_cell(-r, -r, r);
    }

    Ok(ViewshedOutput {
        width: w,
        height: h,
        mode,
        values,
        valid_mask,
        visible_cells,
        evaluated_cells,
        observer_ground_elevation_m: obs_ground_z,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_sphere_curvature_horizon_matches_closed_form() {
        // Smooth flat-datum DEM (z = 0 everywhere) on WGS84 at lat=45°N.
        // Observer height h_obs = 10.0 m, target height = 0.0 m, k = 0.13.
        // Theoretical horizon distance: s_h = sqrt(2 * R_eff * h_obs)
        // where R_eff = R_local / (1 - k).
        let r_local = 6_378_065.0_f64;
        let k = 0.13_f64;
        let h_obs = 10.0_f64;
        let s_horizon = (2.0 * r_local * h_obs / (1.0 - k)).sqrt(); // ~12,108 m

        let n = 201usize;
        let step_m = 200.0; // spans [-20,000, +20,000] m
        let dem = vec![0.0_f32; n * n];
        let ox = n / 2;
        let oy = n / 2;

        let out = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: step_m,
                dy_m: step_m,
                observer_height_m: h_obs,
                target_height_m: 0.0,
                observer_elevation_m: None,
                max_radius_m: 20_000.0,
                azimuth_range: None,
                refraction_k: k,
                gaussian_radius_m: r_local,
                mode: ViewshedMode::Binary,
            },
        )
        .unwrap();

        // Compare against exact analytical sphere visibility within 1 pixel of the horizon ring.
        let mut exact_match = 0usize;
        let mut total = 0usize;
        for row in 0..n {
            for col in 0..n {
                let idx = row * n + col;
                if !out.valid_mask[idx] {
                    continue;
                }
                let s = (((col as isize - ox as isize) as f64) * step_m)
                    .hypot(((oy as isize - row as isize) as f64) * step_m);
                if (s - s_horizon).abs() <= step_m {
                    continue;
                }
                let expected = if s <= s_horizon { 1.0 } else { 0.0 };
                if (out.values[idx] - expected).abs() < 0.5 {
                    exact_match += 1;
                }
                total += 1;
            }
        }
        let agreement = exact_match as f64 / total as f64;
        assert!(agreement >= 0.99, "sphere agreement={agreement:.4}");
    }

    #[test]
    fn ridge_occlusion_and_agl_deficit_recover_exact_ray_geometry() {
        // Flat plane z=0, vertical wall of height 100 m at col = ox + 10 (distance 1000 m),
        // observer at z_obs = 0 + 0 = 0 m. On flat Earth (R = inf), ray through wall top
        // has slope 100 / 1000 = 0.1, so at distance 2000 m (col = ox + 20) ray height = 200 m.
        let n = 51usize;
        let ox = 10usize;
        let oy = 25usize;
        let step_m = 100.0;
        let mut dem = vec![0.0_f32; n * n];
        for r in 0..n {
            dem[r * n + (ox + 10)] = 100.0;
        }

        let res_bin = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: step_m,
                dy_m: step_m,
                observer_height_m: 0.0,
                target_height_m: 0.0,
                observer_elevation_m: None,
                max_radius_m: 3_500.0,
                azimuth_range: None,
                refraction_k: 0.0,
                gaussian_radius_m: f64::INFINITY,
                mode: ViewshedMode::Binary,
            },
        )
        .unwrap();
        // Before and on wall: visible; behind wall at ox+20: occluded
        assert_eq!(res_bin.values[oy * n + (ox + 5)], 1.0);
        assert_eq!(res_bin.values[oy * n + (ox + 10)], 1.0);
        assert_eq!(res_bin.values[oy * n + (ox + 20)], 0.0);

        let res_agl = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: step_m,
                dy_m: step_m,
                observer_height_m: 0.0,
                target_height_m: 15.0,
                observer_elevation_m: None,
                max_radius_m: 3_500.0,
                azimuth_range: None,
                refraction_k: 0.0,
                gaussian_radius_m: f64::INFINITY,
                mode: ViewshedMode::AglDeficit,
            },
        )
        .unwrap();
        // At ox+20 (2000m), ray=200m, ground=0m, target_h=15m -> deficit = 185.0 m
        assert!((res_agl.values[oy * n + (ox + 20)] - 185.0).abs() < 1e-3);
        assert_eq!(res_agl.values[oy * n + (ox + 5)], 0.0);
    }

    #[test]
    fn azimuthal_sector_and_nan_transparency_and_observer_nodata_guards() {
        let n = 21usize;
        let ox = 10usize;
        let oy = 10usize;
        let mut dem = vec![10.0_f32; n * n];
        // Interior NaN at (ox+2, oy) should NOT occlude (ox+4, oy) and must stay invalid/NaN.
        dem[oy * n + (ox + 2)] = f32::NAN;

        // Sector [330, 30] wraps across North (0°)
        let out = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: 100.0,
                dy_m: 100.0,
                observer_height_m: 2.0,
                target_height_m: 0.0,
                observer_elevation_m: None,
                max_radius_m: 900.0,
                azimuth_range: Some([330.0, 30.0]),
                refraction_k: 0.13,
                gaussian_radius_m: 6_378_000.0,
                mode: ViewshedMode::Binary,
            },
        )
        .unwrap();
        // North (oy - 5, ox) is az=0° -> inside [330, 30]
        assert_eq!(out.values[(oy - 5) * n + ox], 1.0);
        // South (oy + 5, ox) is az=180° -> outside [330, 30]
        assert!(!out.valid_mask[(oy + 5) * n + ox]);
        assert!(out.values[(oy + 5) * n + ox].is_nan());

        // Full 360 check for NaN transparency
        let out_full = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: 100.0,
                dy_m: 100.0,
                observer_height_m: 2.0,
                target_height_m: 0.0,
                observer_elevation_m: None,
                max_radius_m: 900.0,
                azimuth_range: None,
                refraction_k: 0.13,
                gaussian_radius_m: 6_378_000.0,
                mode: ViewshedMode::Binary,
            },
        )
        .unwrap();
        assert!(!out_full.valid_mask[oy * n + (ox + 2)]);
        assert!(out_full.values[oy * n + (ox + 2)].is_nan());
        assert_eq!(out_full.values[oy * n + (ox + 4)], 1.0);

        // Observer on NaN without override -> ObserverOnNodata; with override -> succeeds
        dem[oy * n + ox] = f32::NAN;
        let err = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: 100.0,
                dy_m: 100.0,
                observer_height_m: 2.0,
                target_height_m: 0.0,
                observer_elevation_m: None,
                max_radius_m: 900.0,
                azimuth_range: None,
                refraction_k: 0.13,
                gaussian_radius_m: 6_378_000.0,
                mode: ViewshedMode::Binary,
            },
        )
        .unwrap_err();
        assert_eq!(err, ViewshedError::ObserverOnNodata);

        let ok = compute_viewshed(
            &dem,
            &ViewshedParams {
                width: n,
                height: n,
                obs_col: ox,
                obs_row: oy,
                dx_m: 100.0,
                dy_m: 100.0,
                observer_height_m: 2.0,
                target_height_m: 0.0,
                observer_elevation_m: Some(50.0),
                max_radius_m: 900.0,
                azimuth_range: None,
                refraction_k: 0.13,
                gaussian_radius_m: 6_378_000.0,
                mode: ViewshedMode::Binary,
            },
        )
        .unwrap();
        assert_eq!(ok.observer_ground_elevation_m, 50.0);
        assert_eq!(ok.values[oy * n + (ox + 4)], 1.0);
    }
}
