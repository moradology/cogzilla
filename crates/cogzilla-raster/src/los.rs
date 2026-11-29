//! Pure-Rust `#![forbid(unsafe_code)]` Line-of-Sight (LoS) & 1st Fresnel Zone clearance
//! evaluation over WGS84 geodesic terrain transects (#793).

/// Speed of light in vacuum (m/s) for RF carrier wavelength `lambda = c / frequency_hz`.
pub const SPEED_OF_LIGHT_MPS: f64 = 299_792_458.0;

/// Minimum 1st Fresnel Zone clearance fraction recommended for unobstructed RF links (60%).
pub const FRESNEL_CLEAR_THRESHOLD: f64 = 0.60;

/// Per-sample and summary Line-of-Sight & 1st Fresnel Zone clearance result.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileLosResult {
    /// True iff all finite terrain samples along the transect satisfy `clearance_m >= 0.0`.
    pub los_visible: bool,
    /// Per-sample visibility (`Some(true/false)` for finite terrain samples, `None` for nodata).
    pub visible: Vec<Option<bool>>,
    /// Curvature-and-refraction-corrected LoS ray elevation (m) at each sample.
    pub los_elev_m: Vec<f64>,
    /// Vertical clearance `los_elev_m[i] - terrain_m[i]` in metres (`None` on nodata).
    pub clearance_m: Vec<Option<f64>>,
    /// Minimum finite vertical clearance (m) along the transect (`None` if endpoints missing).
    pub min_clearance_m: Option<f64>,
    /// 1st Fresnel Zone radius `F1 = sqrt(lambda * d1 * d2 / (d1 + d2))` in metres when `frequency_mhz` is set.
    pub fresnel_radius_m: Option<Vec<f64>>,
    /// Per-sample clearance ratio `clearance_m[i] / F1[i]` (`None` at endpoints where `F1 == 0` or on nodata).
    pub fresnel_clearance_ratio: Option<Vec<Option<f64>>>,
    /// Minimum interior `fresnel_clearance_ratio` across finite interior samples.
    pub min_fresnel_clearance_ratio: Option<f64>,
    /// `Some(true/false)` indicating whether `min_fresnel_clearance_ratio >= 0.60` when `frequency_mhz` is set.
    pub fresnel_60pct_clear: Option<bool>,
}

/// Evaluate curvature-and-refraction-corrected Line-of-Sight and optional 1st Fresnel Zone
/// clearance along a single geodesic transect `(distances_m, elevations_m)`.
///
/// Uses local WGS84 Gaussian curvature `R_local` with atmospheric refraction factor `(1 - refraction_k)`:
/// `Z_los(d1) = Z_0 + (d1 / D) * (Z_1 - Z_0) - (d1 * d2 / (2 * R_local)) * (1 - refraction_k)`.
pub fn eval_profile_los_fresnel(
    distances_m: &[f64],
    elevations_m: &[f64],
    observer_height_m: f64,
    target_height_m: f64,
    gaussian_radius_m: f64,
    refraction_k: f64,
    frequency_mhz: Option<f64>,
) -> Result<ProfileLosResult, String> {
    let n = distances_m.len();
    if n != elevations_m.len() {
        return Err(format!(
            "profile LoS distance/elevation length mismatch ({n} vs {})",
            elevations_m.len()
        ));
    }
    if n < 2 {
        return Err("profile LoS requires at least 2 samples".into());
    }
    if !observer_height_m.is_finite()
        || !target_height_m.is_finite()
        || !refraction_k.is_finite()
        || gaussian_radius_m <= 0.0
    {
        return Err("invalid LoS height, refraction_k, or gaussian_radius_m".into());
    }
    let lambda_m = match frequency_mhz {
        Some(f_mhz) => {
            if !f_mhz.is_finite() || f_mhz <= 0.0 {
                return Err(format!(
                    "frequency_mhz ({f_mhz}) must be finite and > 0"
                ));
            }
            Some(SPEED_OF_LIGHT_MPS / (f_mhz * 1.0e6))
        }
        None => None,
    };

    let d0 = distances_m[0];
    let total_d = distances_m[n - 1] - d0;
    if !d0.is_finite() || !total_d.is_finite() || total_d <= 0.0 {
        return Err("profile LoS requires positive finite transect length".into());
    }

    let z_start_ground = elevations_m[0];
    let z_end_ground = elevations_m[n - 1];
    if !z_start_ground.is_finite() || !z_end_ground.is_finite() {
        return Err(
            "profile LoS start and end endpoints must have finite elevation (nodata at endpoint)"
                .into(),
        );
    }

    let z0 = z_start_ground + observer_height_m;
    let z1 = z_end_ground + target_height_m;
    let dz = z1 - z0;
    let curv_coeff = if gaussian_radius_m.is_finite() {
        (1.0 - refraction_k) / (2.0 * gaussian_radius_m)
    } else {
        0.0
    };

    let mut los_elev_m = Vec::with_capacity(n);
    let mut clearance_m = Vec::with_capacity(n);
    let mut visible = Vec::with_capacity(n);
    let mut min_clearance: Option<f64> = None;
    let mut los_visible = true;

    let mut f1_vec = lambda_m.map(|_| Vec::with_capacity(n));
    let mut ratio_vec = lambda_m.map(|_| Vec::with_capacity(n));
    let mut min_ratio: Option<f64> = None;

    for i in 0..n {
        let d1 = (distances_m[i] - d0).clamp(0.0, total_d);
        let d2 = (total_d - d1).max(0.0);
        let z_los = z0 + (d1 / total_d) * dz - d1 * d2 * curv_coeff;
        los_elev_m.push(z_los);

        let elev = elevations_m[i];
        let clr = if elev.is_finite() {
            let c = z_los - elev;
            let vis = c >= 0.0;
            if !vis {
                los_visible = false;
            }
            min_clearance = Some(match min_clearance {
                Some(cur) => cur.min(c),
                None => c,
            });
            visible.push(Some(vis));
            clearance_m.push(Some(c));
            Some(c)
        } else {
            visible.push(None);
            clearance_m.push(None);
            None
        };

        if let (Some(lam), Some(f_out), Some(r_out)) =
            (lambda_m, f1_vec.as_mut(), ratio_vec.as_mut())
        {
            let f1 = (lam * d1 * d2 / total_d).max(0.0).sqrt();
            f_out.push(f1);
            if f1 > 1e-9
                && let Some(c) = clr
            {
                let ratio = c / f1;
                min_ratio = Some(match min_ratio {
                    Some(cur) => cur.min(ratio),
                    None => ratio,
                });
                r_out.push(Some(ratio));
            } else {
                r_out.push(None);
            }
        }
    }

    let fresnel_60pct_clear = lambda_m.map(|_| {
        if n <= 2 {
            los_visible
        } else {
            min_ratio.is_some_and(|r| r >= FRESNEL_CLEAR_THRESHOLD)
        }
    });

    Ok(ProfileLosResult {
        los_visible,
        visible,
        los_elev_m,
        clearance_m,
        min_clearance_m: min_clearance,
        fresnel_radius_m: f1_vec,
        fresnel_clearance_ratio: ratio_vec,
        min_fresnel_clearance_ratio: min_ratio,
        fresnel_60pct_clear,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn los_and_fresnel_match_closed_form_to_sub_micrometer() {
        // 20 km link over flat z=0 terrain with 30 m towers at both ends, f = 2400 MHz
        let total_d = 20_000.0_f64;
        let n = 5usize;
        let dists: Vec<f64> = (0..n).map(|i| total_d * (i as f64) / ((n - 1) as f64)).collect();
        let elevs = vec![0.0_f64; n];
        let r_local = 6_378_065.0_f64;
        let k = 0.13_f64;

        let res = eval_profile_los_fresnel(&dists, &elevs, 30.0, 30.0, r_local, k, Some(2400.0))
            .unwrap();
        assert!(res.los_visible);

        // Midpoint d1 = d2 = 10,000 m:
        // Bulge drop = 10,000^2 * 0.87 / (2 * 6,378,065) = 6.82025034 m
        let expected_mid_los = 30.0 - (10_000.0 * 10_000.0 * (1.0 - k)) / (2.0 * r_local);
        assert!((res.los_elev_m[2] - expected_mid_los).abs() < 1e-9);
        assert!((res.clearance_m[2].unwrap() - expected_mid_los).abs() < 1e-9);

        // F1 at midpoint: sqrt(lambda * 10000 * 10000 / 20000) = sqrt(lambda * 5000)
        let lam = SPEED_OF_LIGHT_MPS / 2.4e9;
        let expected_f1 = (lam * 5_000.0).sqrt();
        let f1_vec = res.fresnel_radius_m.as_ref().unwrap();
        assert_eq!(f1_vec[0], 0.0);
        assert_eq!(f1_vec[n - 1], 0.0);
        assert!((f1_vec[2] - expected_f1).abs() < 1e-9);

        let ratio_vec = res.fresnel_clearance_ratio.as_ref().unwrap();
        assert!(ratio_vec[0].is_none());
        assert!((ratio_vec[2].unwrap() - expected_mid_los / expected_f1).abs() < 1e-9);
        assert_eq!(res.fresnel_60pct_clear, Some(true));
    }

    #[test]
    fn ridge_blocks_los_and_fails_60pct_fresnel_clearance() {
        let dists = vec![0.0, 5_000.0, 10_000.0];
        let elevs = vec![100.0, 120.0, 100.0];
        let res =
            eval_profile_los_fresnel(&dists, &elevs, 10.0, 10.0, 6_378_000.0, 0.13, Some(900.0))
                .unwrap();
        assert!(!res.los_visible);
        assert_eq!(res.visible, vec![Some(true), Some(false), Some(true)]);
        assert!(res.clearance_m[1].unwrap() < -10.0);
        assert_eq!(res.fresnel_60pct_clear, Some(false));
    }
}
