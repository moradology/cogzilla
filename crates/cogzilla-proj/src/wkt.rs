//! Pure-Rust OGC WKT1 / WKT2 CRS parser with compound horizontal + vertical splitting.
//!
//! Used by `cogzilla-copc` (LAS VLR `2112` OGC WKT), `cogzilla-zarr` (`spatial_ref` / `crs_wkt`),
//! and `cogzilla-server` (FlatGeobuf zone WKT CRSes).

use crate::crs::{CrsModel, ProjError};
use crate::ellipsoid::{
    AlbersEqualArea, CylindricalEqualArea, Ellipsoid, EqualEarth, Equirectangular,
    HelmertTransform, LambertAzimuthalEqualArea, LambertConformalConic, Mercator,
    ObliqueStereographic, PolarStereographic, Sinusoidal, TransverseMercator,
};
use crate::epsg_table::{WGS84_LIKE_DATUM, WGS84_LIKE_GCS};

/// Parsed WKT CRS containing the horizontal projection model, optional horizontal EPSG code,
/// and vertical Z linear unit conversion factor to metres (`1.0` for metres, `0.3048` for
/// international feet, `1200.0 / 3937.0` for US survey feet).
#[derive(Debug, Clone)]
pub struct ParsedWktCrs {
    pub model: CrsModel,
    pub epsg: Option<u16>,
    pub z_unit_metres: f64,
}

#[derive(Debug, Clone)]
enum WktArg {
    Node(WktNode),
    Str(String),
    Num(f64),
    Ident(String),
}

#[derive(Debug, Clone)]
struct WktNode {
    keyword: String,
    args: Vec<WktArg>,
}

impl WktNode {
    fn kw_upper(&self) -> String {
        self.keyword.to_ascii_uppercase()
    }

    fn name(&self) -> Option<&str> {
        match self.args.first()? {
            WktArg::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn children(&self) -> impl Iterator<Item = &WktNode> {
        self.args.iter().filter_map(|a| match a {
            WktArg::Node(n) => Some(n),
            _ => None,
        })
    }

    fn find_child(&self, keywords: &[&str]) -> Option<&WktNode> {
        self.children().find(|c| {
            let kw = c.kw_upper();
            keywords.iter().any(|k| kw == *k)
        })
    }

    fn numbers(&self) -> impl Iterator<Item = f64> + '_ {
        self.args.iter().filter_map(|a| match a {
            WktArg::Num(n) => Some(*n),
            _ => None,
        })
    }

    fn strings(&self) -> impl Iterator<Item = &str> {
        self.args.iter().filter_map(|a| match a {
            WktArg::Str(s) => Some(s.as_str()),
            _ => None,
        })
    }
}

struct WktParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> WktParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_whitespace() || self.src[self.pos] == 0)
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_node(&mut self) -> Result<WktNode, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err("expected WKT keyword".into());
        }
        let keyword = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        self.skip_ws();
        let open = self.peek().ok_or_else(|| format!("expected '[' after {keyword}"))?;
        if open != b'[' && open != b'(' {
            return Err(format!("expected '[' or '(' after {keyword}"));
        }
        let close = if open == b'[' { b']' } else { b')' };
        self.pos += 1;

        let mut args = Vec::new();
        loop {
            match self.peek() {
                None => return Err(format!("unclosed {keyword} node")),
                Some(b) if b == close => {
                    self.pos += 1;
                    break;
                }
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'"') => {
                    args.push(WktArg::Str(self.parse_string()?));
                }
                Some(b) if b == b'-' || b == b'+' || b == b'.' || b.is_ascii_digit() => {
                    args.push(self.parse_number_or_ident()?);
                }
                Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                    args.push(self.parse_ident_or_node()?);
                }
                Some(other) => {
                    return Err(format!(
                        "unexpected byte {:?} inside {keyword}",
                        other as char
                    ));
                }
            }
        }
        Ok(WktNode { keyword, args })
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.src.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'"' {
                if self.src.get(self.pos) == Some(&b'"') {
                    out.push('"');
                    self.pos += 1;
                    continue;
                }
                return Ok(out);
            }
            out.push(b as char);
        }
        Err("unterminated WKT string literal".into())
    }

    fn parse_number_or_ident(&mut self) -> Result<WktArg, String> {
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b',' || b == b']' || b == b')' || b.is_ascii_whitespace() {
                break;
            }
            self.pos += 1;
        }
        let token = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "invalid UTF-8 in WKT token".to_string())?;
        if let Ok(v) = token.parse::<f64>()
            && v.is_finite()
        {
            Ok(WktArg::Num(v))
        } else {
            Ok(WktArg::Ident(token.to_string()))
        }
    }

    fn parse_ident_or_node(&mut self) -> Result<WktArg, String> {
        let save = self.pos;
        let start = self.pos;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let ident = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        if matches!(self.peek(), Some(b'[' | b'(')) {
            self.pos = save;
            return Ok(WktArg::Node(self.parse_node()?));
        }
        Ok(WktArg::Ident(ident))
    }
}

fn wkt_err(reason: impl Into<String>) -> ProjError {
    ProjError::UnsupportedCrs {
        reason: reason.into(),
        projected: None,
        geographic: None,
        coord_trans: None,
    }
}

fn is_horizontal_crs_kw(kw: &str) -> bool {
    matches!(
        kw,
        "PROJCS"
            | "PROJCRS"
            | "PROJECTEDCRS"
            | "GEOGCS"
            | "GEOGCRS"
            | "GEOGRAPHICCRS"
            | "GEODCRS"
            | "GEODETICCRS"
            | "BASEGEOGCRS"
            | "BASEGEODCRS"
    )
}

fn is_vertical_crs_kw(kw: &str) -> bool {
    matches!(kw, "VERT_CS" | "VERTCRS" | "VERTICALCRS")
}

fn is_geographic_crs_kw(kw: &str) -> bool {
    matches!(
        kw,
        "GEOGCS"
            | "GEOGCRS"
            | "GEOGRAPHICCRS"
            | "GEODCRS"
            | "GEODETICCRS"
            | "BASEGEOGCRS"
            | "BASEGEODCRS"
    )
}

/// Extract a direct `AUTHORITY["EPSG",...]` or `ID["EPSG",...]` numeric code from `node`.
fn direct_epsg(node: &WktNode) -> Option<u16> {
    for child in node.children() {
        let kw = child.kw_upper();
        if kw != "AUTHORITY" && kw != "ID" {
            continue;
        }
        let mut strs = child.strings();
        let Some(auth) = strs.next() else {
            continue;
        };
        if !auth.eq_ignore_ascii_case("EPSG") {
            continue;
        }
        if let Some(code_str) = strs.next()
            && let Ok(code) = code_str.trim().parse::<u16>()
        {
            return Some(code);
        }
        if let Some(code_num) = child.numbers().next()
            && code_num.is_finite()
            && code_num >= 1.0
            && code_num <= f64::from(u16::MAX)
            && (code_num - code_num.round()).abs() < 1e-9
        {
            return Some(code_num.round() as u16);
        }
    }
    None
}

/// Convert a `UNIT` / `LENGTHUNIT` node into metres per linear unit.
fn parse_linear_unit_node(node: &WktNode) -> Option<f64> {
    if let Some(code) = direct_epsg(node) {
        match code {
            9001 => return Some(1.0),
            9002 => return Some(0.3048),
            9003 => return Some(1200.0 / 3937.0),
            _ => {}
        }
    }
    let name_lower = node.name().unwrap_or("").to_ascii_lowercase();
    if name_lower.contains("survey") && (name_lower.contains("foot") || name_lower.contains("feet"))
        || name_lower == "ftus"
        || name_lower == "us_survey_foot"
    {
        return Some(1200.0 / 3937.0);
    }
    if name_lower == "foot"
        || name_lower == "feet"
        || name_lower == "international foot"
        || name_lower == "foot_international"
        || name_lower == "ft"
    {
        return Some(0.3048);
    }
    if name_lower == "metre" || name_lower == "meter" || name_lower == "m" {
        return Some(1.0);
    }
    let factor = node.numbers().next()?;
    if factor.is_finite() && factor > 0.0 {
        // Snap standard truncated decimal spellings (e.g. 0.3048006096012192) to exact 1200/3937.
        let us_ft = 1200.0 / 3937.0;
        if (factor - us_ft).abs() < 1e-9 {
            Some(us_ft)
        } else if (factor - 0.3048).abs() < 1e-9 {
            Some(0.3048)
        } else if (factor - 1.0).abs() < 1e-12 {
            Some(1.0)
        } else {
            Some(factor)
        }
    } else {
        None
    }
}

/// Extract vertical linear unit conversion factor to metres from a `VERT_CS` / `VERTCRS` node.
fn extract_vertical_unit_metres(vert: &WktNode) -> f64 {
    if let Some(unit_node) = vert.find_child(&["UNIT", "LENGTHUNIT"])
        && let Some(u) = parse_linear_unit_node(unit_node)
    {
        return u;
    }
    for child in vert.children() {
        let kw = child.kw_upper();
        if matches!(kw.as_str(), "AXIS" | "CS")
            && let Some(unit_node) = child.find_child(&["UNIT", "LENGTHUNIT"])
            && let Some(u) = parse_linear_unit_node(unit_node)
        {
            return u;
        }
    }
    // Check known vertical EPSG codes when UNIT/LENGTHUNIT is omitted.
    if let Some(code) = direct_epsg(vert) {
        match code {
            6360 | 6357 | 6358 | 6359 => return 1200.0 / 3937.0,
            8228 => return 0.3048,
            _ => {}
        }
    }
    1.0
}

fn find_horiz_and_vert(root: &WktNode) -> Result<(&WktNode, f64), ProjError> {
    let kw = root.kw_upper();
    if kw == "COMPD_CS" || kw == "COMPOUNDCRS" {
        let horiz = root
            .children()
            .find(|c| is_horizontal_crs_kw(&c.kw_upper()))
            .ok_or_else(|| wkt_err("compound WKT CRS is missing horizontal component"))?;
        let z_unit = root
            .children()
            .find(|c| is_vertical_crs_kw(&c.kw_upper()))
            .map(extract_vertical_unit_metres)
            .unwrap_or(1.0);
        return Ok((horiz, z_unit));
    }
    if is_horizontal_crs_kw(&kw) {
        // 3D single CRS (e.g. PROJCRS with ellipsoidal height axis)
        let mut z_unit = 1.0;
        for child in root.children() {
            if child.kw_upper() == "AXIS" {
                let is_up = child.args.iter().any(|a| match a {
                    WktArg::Ident(id) => id.eq_ignore_ascii_case("UP"),
                    WktArg::Str(s) => s.to_ascii_lowercase().contains("height"),
                    _ => false,
                });
                if is_up
                    && let Some(unit_node) = child.find_child(&["UNIT", "LENGTHUNIT"])
                    && let Some(u) = parse_linear_unit_node(unit_node)
                {
                    z_unit = u;
                    break;
                }
            }
        }
        return Ok((root, z_unit));
    }
    Err(wkt_err(format!("unsupported WKT root node '{}'", root.keyword)))
}

/// Extract the horizontal EPSG code from a WKT1/WKT2 string, cleanly splitting
/// `COMPD_CS` / `COMPOUNDCRS` so vertical or compound 3D EPSG codes are never returned.
pub fn extract_horizontal_epsg_from_wkt(wkt: &str) -> Option<u16> {
    let trimmed = wkt.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
    if trimmed.is_empty() {
        return None;
    }
    let mut parser = WktParser::new(trimmed);
    let root = parser.parse_node().ok()?;
    let (horiz, _) = find_horiz_and_vert(&root).ok()?;
    let code = direct_epsg(horiz)?;
    // Filter out inner unit/datum/ellipsoid codes if misplaced as top-level AUTHORITY.
    if matches!(code, 6326 | 7030 | 8901 | 9001 | 9002 | 9003 | 9102 | 9122) {
        return None;
    }
    Some(code)
}

fn datum_name_is_wgs84_like(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    u.contains("WGS_1984")
        || u.contains("WGS 84")
        || u.contains("WGS84")
        || u.contains("NAD83")
        || u.contains("NORTH_AMERICAN_DATUM_1983")
        || u.contains("ETRS89")
        || u.contains("EUROPEAN_TERRESTRIAL_REFERENCE_SYSTEM_1989")
        || u.contains("GDA94")
        || u.contains("GDA2020")
        || u.contains("RGF93")
        || u.contains("JGD2000")
        || u.contains("JGD2011")
        || u.contains("SIRGAS")
        || u.contains("ITRF")
        || u.contains("NZGD2000")
}

fn resolve_ellipsoid_and_datum(geog: &WktNode, sphere_ok: bool) -> Result<(Ellipsoid, Option<HelmertTransform>), ProjError> {
    if let Some(code) = direct_epsg(geog) {
        if code == 4326 {
            return Ok((Ellipsoid::WGS84, None));
        }
        if WGS84_LIKE_GCS.binary_search(&code).is_ok() {
            return Ok((Ellipsoid::GRS80, None));
        }
        match code {
            4267 => return Ok((Ellipsoid::CLARKE_1866, Some(HelmertTransform::NAD27_TO_WGS84))),
            4277 => return Ok((Ellipsoid::AIRY_1830, Some(HelmertTransform::OSGB36_TO_WGS84))),
            4289 => return Ok((Ellipsoid::BESSEL_1841, Some(HelmertTransform::AMERSFOORT_TO_WGS84))),
            4149 | 4150 => return Ok((Ellipsoid::BESSEL_1841, Some(HelmertTransform::CH1903_TO_WGS84))),
            _ => {}
        }
    }

    let datum = geog.find_child(&["DATUM", "GEODETICDATUM", "TRF"]);
    let datum_code = datum.and_then(direct_epsg);
    let datum_name = datum.and_then(WktNode::name).unwrap_or("");
    let datum_upper = datum_name.to_ascii_uppercase();

    let helmert = match datum_code {
        Some(6267) => Some(HelmertTransform::NAD27_TO_WGS84),
        Some(6277) => Some(HelmertTransform::OSGB36_TO_WGS84),
        Some(6289) => Some(HelmertTransform::AMERSFOORT_TO_WGS84),
        Some(6149 | 6150) => Some(HelmertTransform::CH1903_TO_WGS84),
        Some(c) if WGS84_LIKE_DATUM.binary_search(&c).is_ok() => None,
        Some(_) => return Err(wkt_err("WKT datum is not WGS84 or supported shifted datum")),
        None => {
            if datum_upper.contains("NAD27") || datum_upper.contains("NORTH_AMERICAN_DATUM_1927") {
                Some(HelmertTransform::NAD27_TO_WGS84)
            } else if datum_upper.contains("OSGB") {
                Some(HelmertTransform::OSGB36_TO_WGS84)
            } else if datum_upper.contains("AMERSFOORT") {
                Some(HelmertTransform::AMERSFOORT_TO_WGS84)
            } else if datum_upper.contains("CH1903") {
                Some(HelmertTransform::CH1903_TO_WGS84)
            } else if datum_name.is_empty() || datum_name_is_wgs84_like(datum_name) {
                None
            } else {
                return Err(wkt_err(format!("unsupported WKT datum '{datum_name}'")));
            }
        }
    };

    let ellip_node = datum
        .and_then(|d| d.find_child(&["SPHEROID", "ELLIPSOID"]))
        .or_else(|| geog.find_child(&["SPHEROID", "ELLIPSOID"]));

    let ellip = if let Some(en) = ellip_node {
        let mut nums = en.numbers();
        let a = nums.next().unwrap_or(6_378_137.0);
        let rf = nums.next().unwrap_or(298.257_223_563);
        if helmert.is_some() {
            Ellipsoid::new(a, rf)
        } else if (a - 6_378_137.0).abs() < 0.5 && (rf - 298.257_22).abs() < 1e-3 {
            Ellipsoid::new(a, rf)
        } else if sphere_ok && rf == 0.0 && (6.35e6..6.40e6).contains(&a) {
            Ellipsoid::sphere(a)
        } else {
            return Err(wkt_err("WKT ellipsoid is not WGS84/GRS80"));
        }
    } else {
        Ellipsoid::WGS84
    };

    Ok((ellip, helmert))
}

fn collect_parameters(proj_node: &WktNode, default_linear_unit: f64) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    let mut collect_from = |parent: &WktNode| {
        for child in parent.children() {
            if child.kw_upper() != "PARAMETER" {
                continue;
            }
            let Some(name) = child.name() else {
                continue;
            };
            let Some(val) = child.numbers().next() else {
                continue;
            };
            // WKT2 parameters may carry an explicit LENGTHUNIT/ANGLEUNIT/SCALEUNIT.
            let adj = if let Some(lu) = child.find_child(&["LENGTHUNIT", "UNIT"])
                && let Some(param_u) = parse_linear_unit_node(lu)
                && default_linear_unit > 0.0
            {
                val * (param_u / default_linear_unit)
            } else {
                val
            };
            out.push((name.to_ascii_lowercase().replace([' ', '-'], "_"), adj));
        }
    };
    collect_from(proj_node);
    if let Some(conv) = proj_node.find_child(&["CONVERSION"]) {
        collect_from(conv);
    }
    out
}

fn param_val(params: &[(String, f64)], names: &[&str]) -> Option<f64> {
    for target in names {
        if let Some((_, v)) = params.iter().find(|(k, _)| k == target) {
            return Some(*v);
        }
    }
    None
}

fn projection_method_name(proj_node: &WktNode) -> Option<String> {
    if let Some(p) = proj_node.find_child(&["PROJECTION"]) {
        return p.name().map(|s| s.to_ascii_lowercase().replace([' ', '-'], "_"));
    }
    if let Some(conv) = proj_node.find_child(&["CONVERSION"])
        && let Some(m) = conv.find_child(&["METHOD"])
    {
        return m.name().map(|s| s.to_ascii_lowercase().replace([' ', '-'], "_"));
    }
    None
}

fn build_model_from_wkt_params(horiz: &WktNode) -> Result<CrsModel, ProjError> {
    let kw = horiz.kw_upper();
    if is_geographic_crs_kw(&kw) {
        let (_, helmert) = resolve_ellipsoid_and_datum(horiz, false)?;
        return Ok(match helmert {
            Some(h) => CrsModel::DatumShifted {
                inner: Box::new(CrsModel::Geographic),
                helmert: h,
            },
            None => CrsModel::Geographic,
        });
    }

    let geog = horiz
        .find_child(&[
            "GEOGCS",
            "GEOGCRS",
            "GEOGRAPHICCRS",
            "BASEGEOGCRS",
            "BASEGEODCRS",
            "GEODCRS",
        ])
        .ok_or_else(|| wkt_err("projected WKT CRS missing base geographic CRS"))?;

    let method = projection_method_name(horiz)
        .ok_or_else(|| wkt_err("projected WKT CRS missing PROJECTION/METHOD"))?;

    let sphere_ok = method.contains("mercator")
        || method.contains("sinusoidal")
        || method.contains("cylindrical")
        || method.contains("equirectangular")
        || method.contains("plate_carree");

    let (ellip, helmert) = resolve_ellipsoid_and_datum(geog, sphere_ok)?;

    let unit = horiz
        .find_child(&["UNIT", "LENGTHUNIT"])
        .or_else(|| {
            horiz
                .find_child(&["CS"])
                .and_then(|cs| cs.find_child(&["LENGTHUNIT", "UNIT"]))
        })
        .or_else(|| {
            horiz
                .find_child(&["AXIS"])
                .and_then(|ax| ax.find_child(&["LENGTHUNIT", "UNIT"]))
        })
        .and_then(parse_linear_unit_node)
        .unwrap_or(1.0);

    let params = collect_parameters(horiz, unit);
    let lon0 = param_val(
        &params,
        &[
            "central_meridian",
            "longitude_of_origin",
            "longitude_of_natural_origin",
            "longitude_of_false_origin",
            "longitude_of_center",
            "straight_vertical_longitude_from_pole",
        ],
    )
    .unwrap_or(0.0);
    let lat0 = param_val(
        &params,
        &[
            "latitude_of_origin",
            "latitude_of_natural_origin",
            "latitude_of_false_origin",
            "latitude_of_center",
        ],
    )
    .unwrap_or(0.0);
    let k0 = param_val(&params, &["scale_factor", "scale_factor_at_natural_origin"]).unwrap_or(1.0);
    let fe = param_val(
        &params,
        &[
            "false_easting",
            "easting_at_false_origin",
            "easting_at_projection_centre",
        ],
    )
    .unwrap_or(0.0);
    let fn_m = param_val(
        &params,
        &[
            "false_northing",
            "northing_at_false_origin",
            "northing_at_projection_centre",
        ],
    )
    .unwrap_or(0.0);
    let p1 = param_val(
        &params,
        &[
            "standard_parallel_1",
            "latitude_of_1st_standard_parallel",
        ],
    );
    let p2 = param_val(
        &params,
        &[
            "standard_parallel_2",
            "latitude_of_2nd_standard_parallel",
        ],
    );

    let inner = if method.contains("transverse_mercator") {
        let mut tm = TransverseMercator::new(ellip, lon0, lat0, k0, fe, fn_m);
        tm.unit = unit;
        CrsModel::TransverseMercator(tm)
    } else if method.contains("lambert_conformal_conic") || method.contains("lambert_conic_conformal") {
        if let Some(sp1) = p1 {
            let sp2 = p2.unwrap_or(sp1);
            let mut lcc = LambertConformalConic::new_2sp(ellip, sp1, sp2, lat0, lon0, fe, fn_m);
            lcc.unit = unit;
            CrsModel::LambertConformalConic(lcc)
        } else {
            let mut lcc = LambertConformalConic::new_1sp(ellip, lat0, lon0, k0, fe, fn_m);
            lcc.unit = unit;
            CrsModel::LambertConformalConic(lcc)
        }
    } else if method.contains("albers") {
        let sp1 = p1.ok_or_else(|| wkt_err("Albers WKT missing standard_parallel_1"))?;
        let sp2 = p2.unwrap_or(sp1);
        let mut alb = AlbersEqualArea::new(ellip, sp1, sp2, lat0, lon0, fe, fn_m);
        alb.unit = unit;
        CrsModel::Albers(alb)
    } else if method.contains("polar_stereographic") {
        let lat_ts = p1.unwrap_or(lat0);
        let mut ps = if lat_ts.abs() > 90.0 - 1e-9 {
            PolarStereographic::new_pole_scale(ellip, lat_ts < 0.0, k0, lon0, fe, fn_m)
        } else {
            PolarStereographic::new(ellip, lat_ts, lon0, fe, fn_m)
        };
        ps.unit = unit;
        CrsModel::PolarStereographic(ps)
    } else if method.contains("oblique_stereographic") {
        let mut os = ObliqueStereographic::new(ellip, lat0, lon0, k0, fe, fn_m);
        os.unit = unit;
        CrsModel::ObliqueStereographic(os)
    } else if method.contains("lambert_azimuthal_equal_area") {
        let mut p = LambertAzimuthalEqualArea::new(ellip, lat0, lon0, fe, fn_m);
        p.unit = unit;
        CrsModel::Laea(p)
    } else if method.contains("sinusoidal") {
        let mut p = Sinusoidal::new(ellip, lon0, fe, fn_m);
        p.unit = unit;
        CrsModel::Sinusoidal(p)
    } else if method.contains("cylindrical_equal_area") {
        let lat_ts = p1.unwrap_or(lat0);
        let mut p = CylindricalEqualArea::new(ellip, lat_ts, lon0, fe, fn_m);
        p.unit = unit;
        CrsModel::CylindricalEqualArea(p)
    } else if method.contains("equal_earth") {
        let mut p = EqualEarth::new(ellip, lon0, fe, fn_m);
        p.unit = unit;
        CrsModel::EqualEarth(p)
    } else if method.contains("equirectangular") || method.contains("plate_carree") {
        let lat_ts = p1.unwrap_or(0.0);
        let mut p = Equirectangular::new(ellip, lat_ts, lat0, lon0, fe, fn_m);
        p.unit = unit;
        CrsModel::Equirectangular(p)
    } else if method.contains("mercator_auxiliary_sphere")
        || method.contains("popular_visualisation_pseudo_mercator")
    {
        CrsModel::Epsg3857
    } else if method.contains("mercator") {
        let mut p = if let Some(lat_ts) = p1 {
            Mercator::new_2sp(ellip, lat_ts, lon0, fe, fn_m)
        } else {
            Mercator::new_1sp(ellip, lon0, k0, fe, fn_m)
        };
        p.unit = unit;
        CrsModel::Mercator(p)
    } else {
        return Err(wkt_err(format!("unsupported WKT projection method '{method}'")));
    };

    Ok(match helmert {
        Some(h) => CrsModel::DatumShifted {
            inner: Box::new(inner),
            helmert: h,
        },
        None => inner,
    })
}

/// Parse an OGC WKT1 or WKT2 string (including `COMPD_CS` / `COMPOUNDCRS` compound 3D CRSes)
/// into a horizontal [`CrsModel`], optional horizontal EPSG code, and vertical `z_unit_metres`.
pub fn parse_wkt_crs(wkt: &str) -> Result<ParsedWktCrs, ProjError> {
    let trimmed = wkt.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
    if trimmed.is_empty() {
        return Err(wkt_err("empty WKT CRS string"));
    }
    let mut parser = WktParser::new(trimmed);
    let root = parser.parse_node().map_err(wkt_err)?;
    let (horiz, z_unit_metres) = find_horiz_and_vert(&root)?;

    let epsg = direct_epsg(horiz)
        .filter(|c| !matches!(c, 6326 | 7030 | 8901 | 9001 | 9002 | 9003 | 9102 | 9122));

    if let Some(code) = epsg
        && let Ok(model) = CrsModel::from_epsg(code)
    {
        return Ok(ParsedWktCrs {
            model,
            epsg: Some(code),
            z_unit_metres,
        });
    }

    let model = build_model_from_wkt_params(horiz)?;
    Ok(ParsedWktCrs {
        model,
        epsg,
        z_unit_metres,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_usgs_3dep_compound_wkt1_with_us_survey_foot_z() {
        let wkt = r#"COMPD_CS["NAD83(2011) / California zone 3 (ftUS) + NAVD88 height (ftUS)",PROJCS["NAD83(2011) / California zone 3 (ftUS)",GEOGCS["NAD83(2011)",DATUM["NAD83_National_Spatial_Reference_System_2011",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","1116"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","6318"]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["standard_parallel_1",38.43333333333333],PARAMETER["standard_parallel_2",37.06666666666667],PARAMETER["latitude_of_origin",36.5],PARAMETER["central_meridian",-120.5],PARAMETER["false_easting",6561666.667],PARAMETER["false_northing",1640416.667],UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],AXIS["X",EAST],AXIS["Y",NORTH],AUTHORITY["EPSG","6418"]],VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005,AUTHORITY["EPSG","5103"]],UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],AXIS["Gravity-related height",UP],AUTHORITY["EPSG","6360"]]]"#;
        let parsed = parse_wkt_crs(wkt).unwrap();
        assert_eq!(parsed.epsg, Some(6418));
        assert_eq!(extract_horizontal_epsg_from_wkt(wkt), Some(6418));
        assert!((parsed.z_unit_metres - 1200.0 / 3937.0).abs() < 1e-12);
        assert!((parsed.model.linear_unit_metres() - 1200.0 / 3937.0).abs() < 1e-12);
    }

    #[test]
    fn parses_usgs_3dep_compound_wkt2_with_foot_and_utm_metres() {
        let wkt2 = r#"COMPOUNDCRS["NAD83(2011) / UTM zone 10N + NAVD88 height (ft)",PROJCRS["NAD83(2011) / UTM zone 10N",BASEGEOGCRS["NAD83(2011)",DATUM["NAD83 (National Spatial Reference System 2011)",ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",6318]],CONVERSION["UTM zone 10N",METHOD["Transverse Mercator"],PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Longitude of natural origin",-123,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]],PARAMETER["False easting",500000,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],ID["EPSG",6339]],VERTCRS["NAVD88 height (ft)",VDATUM["North American Vertical Datum 1988"],CS[vertical,1],AXIS["gravity-related height (H)",up,LENGTHUNIT["foot",0.3048,ID["EPSG",9002]]],ID["EPSG",8228]],ID["EPSG",6349]]"#;
        let parsed = parse_wkt_crs(wkt2).unwrap();
        assert_eq!(parsed.epsg, Some(6339));
        assert_eq!(extract_horizontal_epsg_from_wkt(wkt2), Some(6339));
        assert!((parsed.z_unit_metres - 0.3048).abs() < 1e-12);
        assert!((parsed.model.linear_unit_metres() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn parses_ign_france_lambert93_and_swisstopo_lv95_ln02() {
        let ign_wkt = r#"COMPD_CS["RGF93 v1 / Lambert-93 + NGF-IGN69 height",PROJCS["RGF93 v1 / Lambert-93",GEOGCS["RGF93 v1",DATUM["Reseau_Geodesique_Francais_1993_v1",SPHEROID["GRS 1980",6378137,298.257222101],AUTHORITY["EPSG","6171"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4171"]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["standard_parallel_1",49],PARAMETER["standard_parallel_2",44],PARAMETER["latitude_of_origin",46.5],PARAMETER["central_meridian",3],PARAMETER["false_easting",700000],PARAMETER["false_northing",6600000],UNIT["metre",1],AUTHORITY["EPSG","2154"]],VERT_CS["NGF-IGN69 height",VERT_DATUM["Nivellement General de la France - IGN69",2005],UNIT["metre",1],AXIS["Gravity-related height",UP],AUTHORITY["EPSG","5720"]]]"#;
        let ign = parse_wkt_crs(ign_wkt).unwrap();
        assert_eq!(ign.epsg, Some(2154));
        assert!((ign.z_unit_metres - 1.0).abs() < 1e-12);
        let (lon, lat) = ign.model.to_lonlat_deg(700_000.0, 6_600_000.0);
        assert!((lon - 3.0).abs() < 1e-6 && (lat - 46.5).abs() < 1e-6);

        let swiss_wkt = r#"COMPD_CS["CH1903+ / LV95 + LN02 height",PROJCS["CH1903+ / LV95",GEOGCS["CH1903+",DATUM["CH1903+",SPHEROID["Bessel 1841",6377397.155,299.1528128],AUTHORITY["EPSG","6150"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4150"]],PROJECTION["Hotine_Oblique_Mercator_Azimuth_Center"],UNIT["metre",1],AUTHORITY["EPSG","2056"]],VERT_CS["LN02 height",VERT_DATUM["Landesnivellement 1902",2005],UNIT["metre",1],AXIS["Gravity-related height",UP],AUTHORITY["EPSG","5728"]]]"#;
        let swiss = parse_wkt_crs(swiss_wkt).unwrap();
        assert_eq!(swiss.epsg, Some(2056));
        assert!((swiss.z_unit_metres - 1.0).abs() < 1e-12);
        let (slon, slat) = swiss.model.to_lonlat_deg(2_600_000.0, 1_200_000.0);
        assert!((slon - 7.439_583).abs() < 0.01 && (slat - 46.952_405).abs() < 0.01);
    }

    #[test]
    fn parses_parameterized_wkt_without_outer_epsg_and_ignores_inner_unit_codes() {
        let wkt = r#"PROJCS["Custom UTM 10N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_horizontal_epsg_from_wkt(wkt), None);
        let parsed = parse_wkt_crs(wkt).unwrap();
        assert_eq!(parsed.epsg, None);
        assert!((parsed.z_unit_metres - 1.0).abs() < 1e-12);
        let (lon, lat) = parsed.model.to_lonlat_deg(500_000.0, 0.0);
        assert!((lon - (-123.0)).abs() < 1e-6 && lat.abs() < 1e-6);
    }
}
