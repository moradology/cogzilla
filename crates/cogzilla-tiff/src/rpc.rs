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
mod tests;
