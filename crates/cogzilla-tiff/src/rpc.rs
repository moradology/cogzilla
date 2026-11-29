use cogzilla_raster::Affine2D;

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

/// RPC00A -> RPC00B permutation: `rpc00b[i] = rpc00a[RPC00A_TO_B[i]]`.
const RPC00A_TO_B: [usize; 20] = [
    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 7, 11, 14, 17, 12, 15, 18, 13, 16, 19,
];

fn permute_rpc00a_to_b(coeffs: &mut [f64; 20]) {
    let orig = *coeffs;
    for (i, &src_idx) in RPC00A_TO_B.iter().enumerate() {
        coeffs[i] = orig[src_idx];
    }
}

fn parse_coeff_20(s: &str) -> Option<[f64; 20]> {
    let mut out = [0.0f64; 20];
    let mut count = 0usize;
    for tok in s.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if count >= 20 {
            return None;
        }
        let v = tok.parse::<f64>().ok()?;
        if !v.is_finite() {
            return None;
        }
        out[count] = v;
        count += 1;
    }
    (count == 20).then_some(out)
}

pub fn parse_bool_flag(s: &str) -> bool {
    let t = s.trim();
    t.eq_ignore_ascii_case("yes")
        || t.eq_ignore_ascii_case("true")
        || t == "1"
}

impl RpcCoeffs {
    /// Validate that all coefficients and offsets are finite, all five scales are non-zero,
    /// and neither denominator polynomial is identically zero.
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

    /// Parse the 92-double `RPCCoefficientTag` (TIFF Tag 50844) layout.
    pub fn from_tag_50844(vals: &[f64], pixel_is_area: bool) -> Option<Self> {
        if vals.len() != 92 {
            return None;
        }
        let mut line_num_coeff = [0.0f64; 20];
        let mut line_den_coeff = [0.0f64; 20];
        let mut samp_num_coeff = [0.0f64; 20];
        let mut samp_den_coeff = [0.0f64; 20];
        line_num_coeff.copy_from_slice(&vals[12..32]);
        line_den_coeff.copy_from_slice(&vals[32..52]);
        samp_num_coeff.copy_from_slice(&vals[52..72]);
        samp_den_coeff.copy_from_slice(&vals[72..92]);
        let rpc = Self {
            err_bias: vals[0],
            err_rand: vals[1],
            line_off: vals[2],
            samp_off: vals[3],
            lat_off: vals[4],
            long_off: vals[5],
            height_off: vals[6],
            line_scale: vals[7],
            samp_scale: vals[8],
            lat_scale: vals[9],
            long_scale: vals[10],
            height_scale: vals[11],
            line_num_coeff,
            line_den_coeff,
            samp_num_coeff,
            samp_den_coeff,
            pixel_is_area,
        };
        rpc.is_valid().then_some(rpc)
    }

    /// Parse `GDAL_METADATA` (Tag 42112) `domain="RPC"` `(name, value)` items.
    pub fn from_gdal_metadata_items(items: &[(&str, &str)], mut pixel_is_area: bool) -> Option<Self> {
        let mut err_bias = 0.0f64;
        let mut err_rand = 0.0f64;
        let mut line_off: Option<f64> = None;
        let mut samp_off: Option<f64> = None;
        let mut lat_off: Option<f64> = None;
        let mut long_off: Option<f64> = None;
        let mut height_off: Option<f64> = None;
        let mut line_scale: Option<f64> = None;
        let mut samp_scale: Option<f64> = None;
        let mut lat_scale: Option<f64> = None;
        let mut long_scale: Option<f64> = None;
        let mut height_scale: Option<f64> = None;
        let mut line_num_coeff: Option<[f64; 20]> = None;
        let mut line_den_coeff: Option<[f64; 20]> = None;
        let mut samp_num_coeff: Option<[f64; 20]> = None;
        let mut samp_den_coeff: Option<[f64; 20]> = None;

        for &(name, val) in items {
            let v_trim = val.trim();
            if name.eq_ignore_ascii_case("ERR_BIAS") {
                if let Ok(v) = v_trim.parse::<f64>() {
                    err_bias = v;
                }
            } else if name.eq_ignore_ascii_case("ERR_RAND") {
                if let Ok(v) = v_trim.parse::<f64>() {
                    err_rand = v;
                }
            } else if name.eq_ignore_ascii_case("LINE_OFF") {
                line_off = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("SAMP_OFF")
                || name.eq_ignore_ascii_case("SAMPLE_OFF")
            {
                samp_off = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("LAT_OFF") {
                lat_off = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("LONG_OFF")
                || name.eq_ignore_ascii_case("LON_OFF")
            {
                long_off = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("HEIGHT_OFF") {
                height_off = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("LINE_SCALE") {
                line_scale = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("SAMP_SCALE")
                || name.eq_ignore_ascii_case("SAMPLE_SCALE")
            {
                samp_scale = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("LAT_SCALE") {
                lat_scale = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("LONG_SCALE")
                || name.eq_ignore_ascii_case("LON_SCALE")
            {
                long_scale = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("HEIGHT_SCALE") {
                height_scale = v_trim.parse::<f64>().ok();
            } else if name.eq_ignore_ascii_case("LINE_NUM_COEFF") {
                line_num_coeff = parse_coeff_20(v_trim);
            } else if name.eq_ignore_ascii_case("LINE_DEN_COEFF") {
                line_den_coeff = parse_coeff_20(v_trim);
            } else if name.eq_ignore_ascii_case("SAMP_NUM_COEFF")
                || name.eq_ignore_ascii_case("SAMPLE_NUM_COEFF")
            {
                samp_num_coeff = parse_coeff_20(v_trim);
            } else if name.eq_ignore_ascii_case("SAMP_DEN_COEFF")
                || name.eq_ignore_ascii_case("SAMPLE_DEN_COEFF")
            {
                samp_den_coeff = parse_coeff_20(v_trim);
            } else if name.eq_ignore_ascii_case("RPC_PIXEL_IS_AREA") {
                pixel_is_area = parse_bool_flag(v_trim);
            }
        }

        let rpc = Self {
            err_bias,
            err_rand,
            line_off: line_off?,
            samp_off: samp_off?,
            lat_off: lat_off?,
            long_off: long_off?,
            height_off: height_off?,
            line_scale: line_scale?,
            samp_scale: samp_scale?,
            lat_scale: lat_scale?,
            long_scale: long_scale?,
            height_scale: height_scale?,
            line_num_coeff: line_num_coeff?,
            line_den_coeff: line_den_coeff?,
            samp_num_coeff: samp_num_coeff?,
            samp_den_coeff: samp_den_coeff?,
            pixel_is_area,
        };
        rpc.is_valid().then_some(rpc)
    }

    /// Parse a `.RPB` sidecar text file (DigitalGlobe / Maxar / Planet `RPC00B` or `RPC00A`).
    pub fn from_rpb(text: &str) -> Option<Self> {
        let mut is_rpc00a = false;
        let mut err_bias = 0.0f64;
        let mut err_rand = 0.0f64;
        let mut line_off: Option<f64> = None;
        let mut samp_off: Option<f64> = None;
        let mut lat_off: Option<f64> = None;
        let mut long_off: Option<f64> = None;
        let mut height_off: Option<f64> = None;
        let mut line_scale: Option<f64> = None;
        let mut samp_scale: Option<f64> = None;
        let mut lat_scale: Option<f64> = None;
        let mut long_scale: Option<f64> = None;
        let mut height_scale: Option<f64> = None;
        let mut line_num_coeff: Option<[f64; 20]> = None;
        let mut line_den_coeff: Option<[f64; 20]> = None;
        let mut samp_num_coeff: Option<[f64; 20]> = None;
        let mut samp_den_coeff: Option<[f64; 20]> = None;

        // Join logical `key = value;` statements across lines (supporting multi-line `(...)` lists
        // and header lines like `BEGIN_GROUP = IMAGE` that omit a trailing `;`).
        let mut rest = text;
        while let Some(eq_idx) = rest.find('=') {
            let key = rest[..eq_idx]
                .rsplit(|c: char| c.is_ascii_whitespace() || c == ';')
                .find(|s| !s.is_empty())
                .unwrap_or("");
            let after_eq = rest[eq_idx + 1..].trim_start();
            let (raw_val, next_rest) = if after_eq.starts_with('(') {
                let close = after_eq.find(')').unwrap_or(after_eq.len());
                let val_slice = &after_eq[..=close.min(after_eq.len().saturating_sub(1))];
                let tail = after_eq.get(close + 1..).unwrap_or("");
                let tail = tail.trim_start().strip_prefix(';').unwrap_or(tail);
                (val_slice, tail)
            } else {
                let end = after_eq.find([';', '\n', '\r']).unwrap_or(after_eq.len());
                let val_slice = after_eq[..end].trim();
                let tail = after_eq.get(end + 1..).unwrap_or("");
                (val_slice, tail)
            };
            rest = next_rest;

            let clean_scalar = |s: &str| -> Option<f64> {
                s.trim()
                    .trim_matches(|c| c == '"' || c == '\'' || c == ';')
                    .trim()
                    .parse::<f64>()
                    .ok()
            };
            let clean_list = |s: &str| -> Option<[f64; 20]> {
                let inner = s
                    .trim()
                    .trim_start_matches('(')
                    .trim_end_matches(')');
                parse_coeff_20(inner)
            };

            if key.eq_ignore_ascii_case("SpecId") || key.eq_ignore_ascii_case("spec_id") {
                let spec = raw_val.trim().trim_matches(|c| c == '"' || c == '\'');
                if spec.eq_ignore_ascii_case("RPC00A") {
                    is_rpc00a = true;
                }
            } else if key.eq_ignore_ascii_case("errBias") || key.eq_ignore_ascii_case("ERR_BIAS") {
                if let Some(v) = clean_scalar(raw_val) {
                    err_bias = v;
                }
            } else if key.eq_ignore_ascii_case("errRand") || key.eq_ignore_ascii_case("ERR_RAND") {
                if let Some(v) = clean_scalar(raw_val) {
                    err_rand = v;
                }
            } else if key.eq_ignore_ascii_case("lineOffset") || key.eq_ignore_ascii_case("LINE_OFF") {
                line_off = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("sampOffset") || key.eq_ignore_ascii_case("SAMP_OFF") {
                samp_off = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("latOffset") || key.eq_ignore_ascii_case("LAT_OFF") {
                lat_off = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("longOffset") || key.eq_ignore_ascii_case("LONG_OFF") {
                long_off = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("heightOffset") || key.eq_ignore_ascii_case("HEIGHT_OFF") {
                height_off = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("lineScale") || key.eq_ignore_ascii_case("LINE_SCALE") {
                line_scale = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("sampScale") || key.eq_ignore_ascii_case("SAMP_SCALE") {
                samp_scale = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("latScale") || key.eq_ignore_ascii_case("LAT_SCALE") {
                lat_scale = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("longScale") || key.eq_ignore_ascii_case("LONG_SCALE") {
                long_scale = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("heightScale") || key.eq_ignore_ascii_case("HEIGHT_SCALE") {
                height_scale = clean_scalar(raw_val);
            } else if key.eq_ignore_ascii_case("lineNumCoef") || key.eq_ignore_ascii_case("LINE_NUM_COEFF") {
                line_num_coeff = clean_list(raw_val);
            } else if key.eq_ignore_ascii_case("lineDenCoef") || key.eq_ignore_ascii_case("LINE_DEN_COEFF") {
                line_den_coeff = clean_list(raw_val);
            } else if key.eq_ignore_ascii_case("sampNumCoef") || key.eq_ignore_ascii_case("SAMP_NUM_COEFF") {
                samp_num_coeff = clean_list(raw_val);
            } else if key.eq_ignore_ascii_case("sampDenCoef") || key.eq_ignore_ascii_case("SAMP_DEN_COEFF") {
                samp_den_coeff = clean_list(raw_val);
            }
        }

        let mut ln = line_num_coeff?;
        let mut ld = line_den_coeff?;
        let mut sn = samp_num_coeff?;
        let mut sd = samp_den_coeff?;
        if is_rpc00a {
            permute_rpc00a_to_b(&mut ln);
            permute_rpc00a_to_b(&mut ld);
            permute_rpc00a_to_b(&mut sn);
            permute_rpc00a_to_b(&mut sd);
        }

        let rpc = Self {
            err_bias,
            err_rand,
            line_off: line_off?,
            samp_off: samp_off?,
            lat_off: lat_off?,
            long_off: long_off?,
            height_off: height_off?,
            line_scale: line_scale?,
            samp_scale: samp_scale?,
            lat_scale: lat_scale?,
            long_scale: long_scale?,
            height_scale: height_scale?,
            line_num_coeff: ln,
            line_den_coeff: ld,
            samp_num_coeff: sn,
            samp_den_coeff: sd,
            pixel_is_area: false,
        };
        rpc.is_valid().then_some(rpc)
    }

    /// Compute a 1st-order tangent `Affine2D` mapping IFD-0 pixel-corner `(col, row)` -> `(lon, lat)`
    /// around `(LONG_OFF, LAT_OFF, HEIGHT_OFF)` for overview GSD estimation (`IfdMeta::pixel_resolution`
    /// and `CogIndex::select_ifd`).
    pub fn nominal_tangent_affine(&self) -> Option<Affine2D> {
        let dl0 = self.line_den_coeff[0];
        let ds0 = self.samp_den_coeff[0];
        if !dl0.is_finite()
            || !ds0.is_finite()
            || dl0.abs() < 1e-12
            || ds0.abs() < 1e-12
        {
            return None;
        }
        let nl0 = self.line_num_coeff[0];
        let ns0 = self.samp_num_coeff[0];

        // Partial derivatives of normalized (c_n, r_n) w.r.t. normalized (L, P) at (0, 0, 0):
        // d(N/D)/dX = (dN/dX * D - N * dD/dX) / D^2
        let dcn_dl = (self.samp_num_coeff[1] * ds0 - ns0 * self.samp_den_coeff[1]) / (ds0 * ds0);
        let dcn_dp = (self.samp_num_coeff[2] * ds0 - ns0 * self.samp_den_coeff[2]) / (ds0 * ds0);
        let drn_dl = (self.line_num_coeff[1] * dl0 - nl0 * self.line_den_coeff[1]) / (dl0 * dl0);
        let drn_dp = (self.line_num_coeff[2] * dl0 - nl0 * self.line_den_coeff[2]) / (dl0 * dl0);

        // Forward Jacobian d(samp, line) / d(lon, lat)
        let ds_dlon = dcn_dl * (self.samp_scale / self.long_scale);
        let ds_dlat = dcn_dp * (self.samp_scale / self.lat_scale);
        let dl_dlon = drn_dl * (self.line_scale / self.long_scale);
        let dl_dlat = drn_dp * (self.line_scale / self.lat_scale);

        let det = ds_dlon * dl_dlat - ds_dlat * dl_dlon;
        if !det.is_finite() || det.abs() < 1e-18 {
            return None;
        }

        // Inverse Jacobian d(lon, lat) / d(samp, line)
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
mod tests {
    use super::*;

    fn sample_rpc00b() -> RpcCoeffs {
        let mut line_num = [0.0; 20];
        let mut line_den = [0.0; 20];
        let mut samp_num = [0.0; 20];
        let mut samp_den = [0.0; 20];
        line_num[2] = -1.0; // -P (north-up)
        line_num[3] = 0.02; // height parallax
        line_den[0] = 1.0;
        samp_num[1] = 1.0; // +L
        samp_num[3] = 0.05; // off-nadir height parallax
        samp_den[0] = 1.0;
        RpcCoeffs {
            err_bias: 1.2,
            err_rand: 0.4,
            line_off: 500.0,
            samp_off: 500.0,
            lat_off: 37.75,
            long_off: -122.25,
            height_off: 100.0,
            line_scale: 500.0,
            samp_scale: 500.0,
            lat_scale: 0.05,
            long_scale: 0.05,
            height_scale: 500.0,
            line_num_coeff: line_num,
            line_den_coeff: line_den,
            samp_num_coeff: samp_num,
            samp_den_coeff: samp_den,
            pixel_is_area: false,
        }
    }

    #[test]
    fn parses_tag_50844_and_rejects_zero_scale() {
        let rpc = sample_rpc00b();
        let mut v = Vec::with_capacity(92);
        v.extend_from_slice(&[
            rpc.err_bias,
            rpc.err_rand,
            rpc.line_off,
            rpc.samp_off,
            rpc.lat_off,
            rpc.long_off,
            rpc.height_off,
            rpc.line_scale,
            rpc.samp_scale,
            rpc.lat_scale,
            rpc.long_scale,
            rpc.height_scale,
        ]);
        v.extend_from_slice(&rpc.line_num_coeff);
        v.extend_from_slice(&rpc.line_den_coeff);
        v.extend_from_slice(&rpc.samp_num_coeff);
        v.extend_from_slice(&rpc.samp_den_coeff);
        assert_eq!(v.len(), 92);

        let parsed = RpcCoeffs::from_tag_50844(&v, false).expect("valid 92 doubles");
        assert_eq!(parsed, rpc);
        let (rx, ry) = parsed.nominal_deg_per_px().unwrap();
        assert!((rx - 1e-4).abs() < 1e-12);
        assert!((ry - 1e-4).abs() < 1e-12);

        // Zero-filled 92-double array (like sweep40_mm1) must be rejected cleanly
        let zeros = vec![0.0; 92];
        assert!(RpcCoeffs::from_tag_50844(&zeros, false).is_none());

        // Zero height_scale must be rejected
        let mut bad_h = v.clone();
        bad_h[11] = 0.0;
        assert!(RpcCoeffs::from_tag_50844(&bad_h, false).is_none());

        // NaN coefficient must be rejected
        let mut bad_nan = v.clone();
        bad_nan[12] = f64::NAN;
        assert!(RpcCoeffs::from_tag_50844(&bad_nan, false).is_none());
    }

    #[test]
    fn parses_rpb_rpc00b_and_rpc00a_permutation() {
        let rpb_b = r#"
satId = "WV02";
SpecId = "RPC00B";
BEGIN_GROUP = IMAGE
    errBias = 1.2;
    errRand = 0.4;
    lineOffset = 500.0;
    sampOffset = 500.0;
    latOffset = 37.75;
    longOffset = -122.25;
    heightOffset = 100.0;
    lineScale = 500.0;
    sampScale = 500.0;
    latScale = 0.05;
    longScale = 0.05;
    heightScale = 500.0;
    lineNumCoef = (0, 0, -1, 0.02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    lineDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampNumCoef = (0, 1, 0, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
END_GROUP = IMAGE
END;
"#;
        let parsed = RpcCoeffs::from_rpb(rpb_b).expect("valid RPC00B RPB");
        assert_eq!(parsed, sample_rpc00b());

        // RPC00A puts PLH at index 7, L^2 at 8, L^2P at 12, LP^2 at 14, L^2H at 13, LH^2 at 17, P^2H at 16, PH^2 at 18
        let rpb_a = r#"
SpecId = "RPC00A";
BEGIN_GROUP = IMAGE
    lineOffset = 500; sampOffset = 500; latOffset = 37.75; longOffset = -122.25; heightOffset = 100;
    lineScale = 500; sampScale = 500; latScale = 0.05; longScale = 0.05; heightScale = 500;
    lineNumCoef = (0, 0, -1, 0, 0, 0, 0, 0.77, 0.22, 0, 0, 0, 0.44, 0, 0.55, 0, 0, 0, 0, 0);
    lineDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampNumCoef = (0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    sampDenCoef = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
END_GROUP = IMAGE
"#;
        let parsed_a = RpcCoeffs::from_rpb(rpb_a).expect("valid RPC00A RPB");
        assert_eq!(parsed_a.line_num_coeff[7], 0.22); // L^2
        assert_eq!(parsed_a.line_num_coeff[10], 0.77); // PLH
        assert_eq!(parsed_a.line_num_coeff[12], 0.55); // LP^2
        assert_eq!(parsed_a.line_num_coeff[14], 0.44); // L^2P
    }
}

