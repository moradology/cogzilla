//! RPC00B / RPC00A metadata parsers (GeoTIFF Tag 50844, GDAL `RPC` domain XML items, and `.RPB`
//! sidecar text files).
//!
//! Plain data [`RpcCoeffs`] lives in `cogzilla-raster`; validation and tangent-affine math live
//! in `cogzilla-proj::rpc`.

pub use cogzilla_raster::RpcCoeffs;

/// Validate an [`RpcCoeffs`] struct (delegates to [`RpcCoeffs::is_valid`]).
#[inline]
pub fn rpc_is_valid(rpc: &RpcCoeffs) -> bool {
    rpc.is_valid()
}

/// Compute a 1st-order tangent [`cogzilla_raster::Affine2D`] (delegates to [`RpcCoeffs::nominal_tangent_affine`]).
#[inline]
pub fn rpc_nominal_tangent_affine(rpc: &RpcCoeffs) -> Option<cogzilla_raster::Affine2D> {
    rpc.nominal_tangent_affine()
}

/// Nominal full-resolution GSD in degrees/pixel (delegates to [`RpcCoeffs::nominal_deg_per_px`]).
#[inline]
pub fn rpc_nominal_deg_per_px(rpc: &RpcCoeffs) -> Option<(f64, f64)> {
    rpc.nominal_deg_per_px()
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
    t.eq_ignore_ascii_case("yes") || t.eq_ignore_ascii_case("true") || t == "1"
}

/// Parse the 92-double `RPCCoefficientTag` (TIFF Tag 50844) layout.
pub fn parse_rpc_tag_50844(vals: &[f64], pixel_is_area: bool) -> Option<RpcCoeffs> {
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
    let rpc = RpcCoeffs {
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
    rpc_is_valid(&rpc).then_some(rpc)
}

#[derive(Default)]
struct RpcBuilder {
    err_bias: f64,
    err_rand: f64,
    line_off: Option<f64>,
    samp_off: Option<f64>,
    lat_off: Option<f64>,
    long_off: Option<f64>,
    height_off: Option<f64>,
    line_scale: Option<f64>,
    samp_scale: Option<f64>,
    lat_scale: Option<f64>,
    long_scale: Option<f64>,
    height_scale: Option<f64>,
    line_num_coeff: Option<[f64; 20]>,
    line_den_coeff: Option<[f64; 20]>,
    samp_num_coeff: Option<[f64; 20]>,
    samp_den_coeff: Option<[f64; 20]>,
}

impl RpcBuilder {
    /// `rpb`: the key comes from a `.RPB` file. Each format keeps its own spellings, as GDAL
    /// does: `.RPB` has no `SAMPLE_*` / `LON_*` names, and GDAL metadata has no camelCase ones.
    fn apply(
        &mut self,
        key: &str,
        raw_val: &str,
        rpb: bool,
        parse_scalar: fn(&str) -> Option<f64>,
        parse_list: fn(&str) -> Option<[f64; 20]>,
    ) {
        let key = key.to_ascii_uppercase();
        let other_format = if rpb {
            key.starts_with("SAMPLE_") || key.starts_with("LON_")
        } else {
            !key.contains('_')
        };
        if other_format {
            return;
        }
        match key.as_str() {
            "ERR_BIAS" | "ERRBIAS" => {
                if let Some(v) = parse_scalar(raw_val) {
                    self.err_bias = v;
                }
            }
            "ERR_RAND" | "ERRRAND" => {
                if let Some(v) = parse_scalar(raw_val) {
                    self.err_rand = v;
                }
            }
            "LINE_OFF" | "LINEOFFSET" => self.line_off = parse_scalar(raw_val),
            "SAMP_OFF" | "SAMPLE_OFF" | "SAMPOFFSET" => self.samp_off = parse_scalar(raw_val),
            "LAT_OFF" | "LATOFFSET" => self.lat_off = parse_scalar(raw_val),
            "LONG_OFF" | "LON_OFF" | "LONGOFFSET" => self.long_off = parse_scalar(raw_val),
            "HEIGHT_OFF" | "HEIGHTOFFSET" => self.height_off = parse_scalar(raw_val),
            "LINE_SCALE" | "LINESCALE" => self.line_scale = parse_scalar(raw_val),
            "SAMP_SCALE" | "SAMPLE_SCALE" | "SAMPSCALE" => self.samp_scale = parse_scalar(raw_val),
            "LAT_SCALE" | "LATSCALE" => self.lat_scale = parse_scalar(raw_val),
            "LONG_SCALE" | "LON_SCALE" | "LONGSCALE" => self.long_scale = parse_scalar(raw_val),
            "HEIGHT_SCALE" | "HEIGHTSCALE" => self.height_scale = parse_scalar(raw_val),
            "LINE_NUM_COEFF" | "LINENUMCOEF" => self.line_num_coeff = parse_list(raw_val),
            "LINE_DEN_COEFF" | "LINEDENCOEF" => self.line_den_coeff = parse_list(raw_val),
            "SAMP_NUM_COEFF" | "SAMPLE_NUM_COEFF" | "SAMPNUMCOEF" => {
                self.samp_num_coeff = parse_list(raw_val);
            }
            "SAMP_DEN_COEFF" | "SAMPLE_DEN_COEFF" | "SAMPDENCOEF" => {
                self.samp_den_coeff = parse_list(raw_val);
            }
            _ => {}
        }
    }

    fn finish(self, pixel_is_area: bool, is_rpc00a: bool) -> Option<RpcCoeffs> {
        let mut ln = self.line_num_coeff?;
        let mut ld = self.line_den_coeff?;
        let mut sn = self.samp_num_coeff?;
        let mut sd = self.samp_den_coeff?;
        if is_rpc00a {
            for coeffs in [&mut ln, &mut ld, &mut sn, &mut sd] {
                permute_rpc00a_to_b(coeffs);
            }
        }
        let rpc = RpcCoeffs {
            err_bias: self.err_bias,
            err_rand: self.err_rand,
            line_off: self.line_off?,
            samp_off: self.samp_off?,
            lat_off: self.lat_off?,
            long_off: self.long_off?,
            height_off: self.height_off?,
            line_scale: self.line_scale?,
            samp_scale: self.samp_scale?,
            lat_scale: self.lat_scale?,
            long_scale: self.long_scale?,
            height_scale: self.height_scale?,
            line_num_coeff: ln,
            line_den_coeff: ld,
            samp_num_coeff: sn,
            samp_den_coeff: sd,
            pixel_is_area,
        };
        rpc_is_valid(&rpc).then_some(rpc)
    }
}

/// Parse `GDAL_METADATA` (Tag 42112) `domain="RPC"` `(name, value)` items.
pub fn parse_rpc_gdal_metadata_items(
    items: &[(&str, &str)],
    mut pixel_is_area: bool,
) -> Option<RpcCoeffs> {
    let mut b = RpcBuilder::default();
    for &(name, val) in items {
        let v_trim = val.trim();
        if name.eq_ignore_ascii_case("RPC_PIXEL_IS_AREA") {
            pixel_is_area = parse_bool_flag(v_trim);
        } else {
            b.apply(name, v_trim, false, |s| s.parse::<f64>().ok(), parse_coeff_20);
        }
    }
    b.finish(pixel_is_area, false)
}

/// Parse a `.RPB` sidecar text file (DigitalGlobe / Maxar / Planet `RPC00B` or `RPC00A`).
pub fn parse_rpc_rpb(text: &str) -> Option<RpcCoeffs> {
    let mut is_rpc00a = false;
    let mut b = RpcBuilder::default();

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

        if key.eq_ignore_ascii_case("SpecId") || key.eq_ignore_ascii_case("spec_id") {
            let spec = raw_val.trim().trim_matches(|c| c == '"' || c == '\'');
            if spec.eq_ignore_ascii_case("RPC00A") {
                is_rpc00a = true;
            }
        } else {
            b.apply(
                key,
                raw_val,
                true,
                |s| {
                    s.trim()
                        .trim_matches(|c| c == '"' || c == '\'' || c == ';')
                        .trim()
                        .parse::<f64>()
                        .ok()
                },
                |s| parse_coeff_20(s.trim().trim_start_matches('(').trim_end_matches(')')),
            );
        }
    }

    b.finish(false, is_rpc00a)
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

        let parsed = parse_rpc_tag_50844(&v, false).expect("valid 92 doubles");
        assert_eq!(parsed, rpc);
        let (rx, ry) = rpc_nominal_deg_per_px(&parsed).unwrap();
        assert!((rx - 1e-4).abs() < 1e-12);
        assert!((ry - 1e-4).abs() < 1e-12);

        // Zero-filled 92-double array (like sweep40_mm1) must be rejected cleanly
        let zeros = vec![0.0; 92];
        assert!(parse_rpc_tag_50844(&zeros, false).is_none());

        // Zero height_scale must be rejected
        let mut bad_h = v.clone();
        bad_h[11] = 0.0;
        assert!(parse_rpc_tag_50844(&bad_h, false).is_none());

        // NaN coefficient must be rejected
        let mut bad_nan = v.clone();
        bad_nan[12] = f64::NAN;
        assert!(parse_rpc_tag_50844(&bad_nan, false).is_none());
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
        let parsed = parse_rpc_rpb(rpb_b).expect("valid RPC00B RPB");
        assert_eq!(parsed, sample_rpc00b());
        // GDAL-metadata-only spellings are not RPB keys, as in GDAL.
        let with_gdal_key = rpb_b.replace("END_GROUP", "LON_OFF = 5.0;\nEND_GROUP");
        assert_eq!(parse_rpc_rpb(&with_gdal_key), Some(sample_rpc00b()));
        // ...and RPB camelCase spellings are not GDAL metadata keys.
        let want = sample_rpc00b();
        let coef = |c: &[f64; 20]| c.iter().map(f64::to_string).collect::<Vec<_>>().join(" ");
        let (ln, ld) = (coef(&want.line_num_coeff), coef(&want.line_den_coeff));
        let (sn, sd) = (coef(&want.samp_num_coeff), coef(&want.samp_den_coeff));
        let items = [
            ("ERR_BIAS", "1.2"), ("ERR_RAND", "0.4"), ("LINE_OFF", "500"), ("SAMP_OFF", "500"),
            ("LAT_OFF", "37.75"), ("LONG_OFF", "-122.25"), ("HEIGHT_OFF", "100"),
            ("LINE_SCALE", "500"), ("SAMP_SCALE", "500"), ("LAT_SCALE", "0.05"),
            ("LONG_SCALE", "0.05"), ("HEIGHT_SCALE", "500"), ("LINE_NUM_COEFF", &ln),
            ("LINE_DEN_COEFF", &ld), ("SAMP_NUM_COEFF", &sn), ("SAMP_DEN_COEFF", &sd),
            ("longOffset", "5"),
        ];
        assert_eq!(parse_rpc_gdal_metadata_items(&items, false), Some(want));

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
        let parsed_a = parse_rpc_rpb(rpb_a).expect("valid RPC00A RPB");
        assert_eq!(parsed_a.line_num_coeff[7], 0.22); // L^2
        assert_eq!(parsed_a.line_num_coeff[10], 0.77); // PLH
        assert_eq!(parsed_a.line_num_coeff[12], 0.55); // LP^2
        assert_eq!(parsed_a.line_num_coeff[14], 0.44); // L^2P
    }
}
