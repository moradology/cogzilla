//! Shared datum and ellipsoid classification and WGS84-compatibility gates.
//!
//! Used by WKT/PROJJSON validation (`wkt.rs`) and CF `grid_mapping` resolution (`cogzilla-zarr`)
//! so datum/ellipsoid policy lives in one place inside `cogzilla-proj`.

use crate::ellipsoid::{Ellipsoid, HelmertTransform};

/// Shared WGS84/GRS80-like datum name substrings recognized by both WKT validation and CF
/// `grid_mapping` datum gating.
const WGS84_LIKE_DATUM_CORE_ALIASES: &[&str] = &[
    "wgs 84",
    "wgs84",
    "wgs 1984",
    "world geodetic system 1984",
    "nad83",
    "nad 83",
    "north american datum 1983",
    "etrs89",
    "etrs 89",
    "european terrestrial reference system 1989",
    "gda94",
    "gda2020",
    "geocentric datum of australia",
    "nzgd2000",
    "rgf93",
    "itrf",
    "jgd2000",
    "jgd2011",
    "sirgas",
    "cgcs2000",
];

/// Additional WGS84-like datum aliases recognized by WKT/PROJJSON authority validation.
const WKT_EXTRA_WGS84_DATUM_ALIASES: &[&str] = &[
    "new zealand geodetic datum 2000",
    "reseau geodesique francais 1993",
    "japanese geodetic datum",
    "china geodetic coordinate system 2000",
    "hartebeesthoek94",
];

/// Additional WGS84-like datum aliases accepted by CF `grid_mapping` datum gating.
const CF_EXTRA_WGS84_DATUM_ALIASES: &[&str] = &[
    "nad 1983",
    "etrs 1989",
    "gda 94",
    "grs 1980",
    "grs80",
    "hartebeesthoek",
    "magna",
    "posgar",
    "pz 90",
    "sphere",
    "spherical",
];

/// Historical non-WGS84 datum substrings rejected by CF `grid_mapping` datum gating before
/// checking WGS84-like aliases.
const CF_HISTORICAL_DATUM_DENY: &[&str] = &[
    "nad27",
    "nad 27",
    "nad 1927",
    "north american datum 1927",
    "osgb",
    "ordnance survey of great britain",
    "amersfoort",
    "ch1903",
    "ch 1903",
    "s jtsk",
    "sjtsk",
    "kertau",
    "tananarive",
    "european datum 1950",
    "ed50",
    "ed 50",
    "dhdn",
    "potsdam",
    "tokyo",
    "pulkovo",
    "sad69",
    "agd66",
    "agd84",
    "nzgd49",
    "indian 19",
    "monte mario",
    "rome 1940",
    "ntf",
    "mgi",
];

/// Normalize an arbitrary WKT/PROJJSON label to lower-case ASCII alphanumeric tokens separated by
/// single spaces.
pub(crate) fn normalize_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn normalize_cf_name(s: &str) -> String {
    let replaced = s.trim().to_ascii_lowercase().replace(['_', '-', '/'], " ");
    replaced.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpectedDatum {
    Wgs84Like,
    Nad27,
    Osgb36,
    Amersfoort,
    Ch1903,
    Sjtsk,
    Kertau,
    Tananarive,
    /// Any other Helmert-shifted historical datum identified by its EPSG datum code
    /// (or `0` when no EPSG datum code is recorded).
    ShiftedEpsg(u16),
}

impl ExpectedDatum {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Wgs84Like => "WGS84/GRS80-like datum",
            Self::Nad27 => "NAD27",
            Self::Osgb36 => "OSGB36",
            Self::Amersfoort => "Amersfoort",
            Self::Ch1903 => "CH1903",
            Self::Sjtsk => "S-JTSK",
            Self::Kertau => "Kertau",
            Self::Tananarive => "Tananarive",
            Self::ShiftedEpsg(_) => "non-WGS84 shifted datum",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeclaredDatum {
    Known(ExpectedDatum),
    OtherNonWgs84 { label: String, epsg: Option<u16> },
}

impl DeclaredDatum {
    pub(crate) fn from_expected(d: ExpectedDatum) -> Self {
        Self::Known(d)
    }

    pub(crate) fn matches(&self, expected: ExpectedDatum) -> bool {
        match (self, expected) {
            (Self::Known(d), exp) => *d == exp,
            (Self::OtherNonWgs84 { epsg: Some(d), .. }, ExpectedDatum::ShiftedEpsg(exp)) => {
                exp == 0 || *d == exp
            }
            (Self::OtherNonWgs84 { epsg: None, .. }, ExpectedDatum::ShiftedEpsg(_)) => true,
            (Self::OtherNonWgs84 { .. }, _) => false,
        }
    }

    pub(crate) fn label(&self) -> &str {
        match self {
            Self::Known(d) => d.label(),
            Self::OtherNonWgs84 { label, .. } => label.as_str(),
        }
    }
}

pub(crate) fn classify_datum_name(name: &str) -> Option<DeclaredDatum> {
    let norm = normalize_label(name);
    if norm.is_empty() {
        return None;
    }

    // Specific non-WGS84 historical datums (check before generic patterns!)
    if norm.contains("nad27")
        || norm.contains("nad 27")
        || norm.contains("nad 1927")
        || norm.contains("north american datum 1927")
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Nad27));
    }
    if norm.contains("osgb 1936")
        || norm.contains("osgb36")
        || norm.contains("ordnance survey of great britain 1936")
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Osgb36));
    }
    if norm.contains("amersfoort") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Amersfoort));
    }
    if norm.contains("ch1903") || norm.contains("ch 1903") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Ch1903));
    }
    if norm.contains("s jtsk")
        || norm.contains("sjtsk")
        || norm.contains("system of the unified trigonometrical cadastral network")
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Sjtsk));
    }
    if norm.contains("kertau") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Kertau));
    }
    if norm.contains("tananarive") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Tananarive));
    }

    // Well-known historical non-WGS84 datums not modelled as WGS84-like.
    // More specific vintages must precede generic prefixes (e.g. ED50(1977) before ED50,
    // Pulkovo 1942(58)/(83) before Pulkovo 1942).
    for (pat, label, epsg) in [
        ("european datum 1950 1977", "ED50(1977)", Some(6154)),
        ("european datum 1950 1987", "ED50(1987)", Some(6231)),
        ("european datum 1950", "ED50", Some(6230)),
        ("ed50 1977", "ED50(1977)", Some(6154)),
        ("ed50 1987", "ED50(1987)", Some(6231)),
        ("ed50", "ED50", Some(6230)),
        ("ed 50", "ED50", Some(6230)),
        ("deutsches hauptdreiecksnetz", "DHDN", Some(6314)),
        ("dhdn", "DHDN", Some(6314)),
        ("potsdam", "Potsdam/DHDN", Some(6314)),
        ("tokyo", "Tokyo", Some(6301)),
        ("pulkovo 1942 58", "Pulkovo 1942(58)", Some(6179)),
        ("pulkovo 1942 83", "Pulkovo 1942(83)", Some(6178)),
        ("pulkovo 1942", "Pulkovo 1942", Some(6284)),
        ("pulkovo", "Pulkovo", None),
        ("south american datum 1969", "SAD69", Some(6618)),
        ("sad69", "SAD69", Some(6618)),
        ("australian geodetic datum 1966", "AGD66", Some(6202)),
        ("australian geodetic datum 1984", "AGD84", Some(6203)),
        ("agd66", "AGD66", Some(6202)),
        ("agd84", "AGD84", Some(6203)),
        ("australian geodetic datum", "AGD", None),
        ("new zealand geodetic datum 1949", "NZGD49", Some(6272)),
        ("nzgd49", "NZGD49", Some(6272)),
        ("rt90", "RT90", Some(6124)),
        ("indian 1975", "Indian 1975", Some(6240)),
        ("indian 1954", "Indian 1954", Some(6239)),
        ("nouvelle triangulation francaise", "NTF", Some(6275)),
        ("monte mario", "Monte Mario", Some(6265)),
        ("rome 1940", "Rome 1940", Some(6265)),
        ("militar geographisches institut", "MGI", Some(6312)),
    ] {
        if norm.contains(pat) {
            return Some(DeclaredDatum::OtherNonWgs84 {
                label: label.to_string(),
                epsg,
            });
        }
    }

    // Modern geocentric WGS84 / GRS80-like datums.
    if WGS84_LIKE_DATUM_CORE_ALIASES
        .iter()
        .chain(WKT_EXTRA_WGS84_DATUM_ALIASES.iter())
        .any(|pat| norm.contains(pat))
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Wgs84Like));
    }

    None
}

pub(crate) fn other_non_wgs84_datum(datum_code: u16) -> Option<DeclaredDatum> {
    let label = match datum_code {
        6230 => "ED50",
        6314 => "DHDN",
        6301 => "Tokyo",
        6284 => "Pulkovo 1942",
        6618 => "SAD69",
        6202 => "AGD66",
        6203 => "AGD84",
        6272 => "NZGD49",
        _ => return None,
    };
    Some(DeclaredDatum::OtherNonWgs84 {
        label: label.into(),
        epsg: Some(datum_code),
    })
}

pub(crate) fn classify_datum_epsg(code: u16) -> Option<DeclaredDatum> {
    match code {
        6326 | 6269 | 6258 | 6283 | 6167 | 6171 | 6612 | 6668 | 6674 | 6148 => {
            Some(DeclaredDatum::Known(ExpectedDatum::Wgs84Like))
        }
        6267 => Some(DeclaredDatum::Known(ExpectedDatum::Nad27)),
        6277 => Some(DeclaredDatum::Known(ExpectedDatum::Osgb36)),
        6289 => Some(DeclaredDatum::Known(ExpectedDatum::Amersfoort)),
        6149 | 6150 => Some(DeclaredDatum::Known(ExpectedDatum::Ch1903)),
        6156 => Some(DeclaredDatum::Known(ExpectedDatum::Sjtsk)),
        6245 => Some(DeclaredDatum::Known(ExpectedDatum::Kertau)),
        6297 => Some(DeclaredDatum::Known(ExpectedDatum::Tananarive)),
        _ => other_non_wgs84_datum(code),
    }
}

pub(crate) fn classify_geog_epsg(code: u16) -> Option<DeclaredDatum> {
    code.checked_add(2000).and_then(other_non_wgs84_datum)
}

/// Returns `true` if `name` is an acceptable WGS84-like datum name for an authority-less CF
/// `grid_mapping` (empty, `"unknown"`, `"unnamed"`, or a modern geocentric datum equivalent to
/// WGS84 within ~2 m, excluding historical datums like NAD27/OSGB36/ED50).
pub fn is_wgs84_like_datum_name(name: &str) -> bool {
    let norm = normalize_cf_name(name);
    // Empty or pyproj/GDAL's sentinel `"unknown"` / `"unnamed"` means no datum was named
    // (standard `pyproj.CRS.to_cf()` output for WGS84/sphere grids); the ellipsoid gate still
    // enforces WGS84/GRS80/sphere. Named unknown datums like `"Unknown Historical Datum"` stay
    // rejected below.
    if norm.is_empty() || matches!(norm.as_str(), "unknown" | "unnamed") {
        return true;
    }
    if CF_HISTORICAL_DATUM_DENY.iter().any(|pat| norm.contains(pat)) {
        return false;
    }
    WGS84_LIKE_DATUM_CORE_ALIASES
        .iter()
        .chain(CF_EXTRA_WGS84_DATUM_ALIASES.iter())
        .any(|pat| norm.contains(pat))
}

/// Returns `true` if `name` is an acceptable WGS84/GRS80 or spherical ellipsoid name for an
/// authority-less CF `grid_mapping` that omits numeric ellipsoid parameters.
pub fn is_wgs84_like_ellipsoid_name(name: &str) -> bool {
    let norm = normalize_cf_name(name);
    if norm.is_empty() {
        return true;
    }
    [
        "wgs 84",
        "wgs84",
        "wgs 1984",
        "grs 1980",
        "grs80",
        "grs 80",
        "sphere",
        "spherical",
    ]
    .iter()
    .any(|pat| norm.contains(pat))
}

/// CF `grid_mapping` datum and ellipsoid metadata passed to [`resolve_cf_datum`].
#[derive(Debug, Clone, Copy)]
pub struct CfDatumDeclaration<'a> {
    /// Optional `horizontal_datum_name` attribute value.
    pub horizontal_datum_name: Option<&'a str>,
    /// Optional `reference_ellipsoid_name` attribute value.
    pub reference_ellipsoid_name: Option<&'a str>,
    /// `true` when any numeric ellipsoid attribute (`semi_major_axis`, `earth_radius`,
    /// `inverse_flattening`, or `semi_minor_axis`) was explicitly present in the CF attributes.
    pub has_numeric_ellipsoid: bool,
    /// Present `towgs84` numeric parameters (`Some(&[])` when the attribute key exists but yielded
    /// no valid numbers; `None` when the attribute key is absent).
    pub towgs84: Option<&'a [f64]>,
}

/// Validate a CF `grid_mapping` ellipsoid and datum declaration against the 2 m WGS84 gate (or
/// construct a [`HelmertTransform`] when an explicit `towgs84` shift is supplied).
///
/// Returns `Ok(None)` when the CRS can be treated directly as WGS84-compatible without a Helmert
/// datum shift, `Ok(Some(transform))` when a non-trivial `towgs84` shift applies, or `Err(detail)`
/// when the ellipsoid or datum cannot be safely mapped to WGS84.
pub fn resolve_cf_datum(
    ellip: Ellipsoid,
    declaration: CfDatumDeclaration<'_>,
) -> Result<Option<HelmertTransform>, String> {
    if !ellip.a.is_finite() || ellip.a <= 0.0 || !ellip.f.is_finite() || ellip.f < 0.0 {
        return Err("invalid ellipsoid parameters in CF grid_mapping".into());
    }

    let is_wgs84_like_ellip = (ellip.a - 6_378_137.0).abs() < 0.5
        && ellip.f > 0.0
        && ((1.0 / ellip.f) - 298.257_22).abs() < 1e-3;
    let is_earth_sphere = ellip.f == 0.0 && (6.35e6..6.40e6).contains(&ellip.a);

    // Explicit `towgs84` (3 or 7 parameters) provides a known Helmert transform to WGS84.
    if let Some(vals) = declaration.towgs84 {
        let (dx, dy, dz, rx, ry, rz, ds) = match vals {
            [dx, dy, dz] => (*dx, *dy, *dz, 0.0, 0.0, 0.0, 0.0),
            [dx, dy, dz, rx, ry, rz, ds] => (*dx, *dy, *dz, *rx, *ry, *rz, *ds),
            _ => {
                return Err(
                    "CF towgs84 attribute must contain 3 or 7 finite numeric parameters".into(),
                );
            }
        };
        if ![dx, dy, dz, rx, ry, rz, ds].iter().all(|v| v.is_finite()) {
            return Err("CF towgs84 parameters must be finite".into());
        }
        let is_zero = dx.abs() < 1e-6
            && dy.abs() < 1e-6
            && dz.abs() < 1e-6
            && rx.abs() < 1e-9
            && ry.abs() < 1e-9
            && rz.abs() < 1e-9
            && ds.abs() < 1e-9;
        if is_zero && (is_wgs84_like_ellip || is_earth_sphere) {
            return Ok(None);
        }
        return Ok(Some(HelmertTransform::position_vector(
            ellip,
            [dx, dy, dz],
            [rx, ry, rz],
            ds,
        )));
    }

    // No `towgs84` and no EPSG code: apply the 2 m WGS84 datum/ellipsoid gate
    // (accepting WGS84/GRS80 and spherical Earth models).
    if !is_wgs84_like_ellip && !is_earth_sphere {
        return Err(
            "ellipsoid is not WGS84 or GRS80 (and no EPSG code or towgs84 datum shift was provided), so the datum shift is unknown"
                .into(),
        );
    }

    if let Some(datum) = declaration.horizontal_datum_name
        && !is_wgs84_like_datum_name(datum)
    {
        return Err(format!(
            "horizontal_datum_name {datum:?} is not WGS84 or one equivalent to it within about 2 m"
        ));
    }

    if !declaration.has_numeric_ellipsoid
        && let Some(ename) = declaration.reference_ellipsoid_name
        && !is_wgs84_like_ellipsoid_name(ename)
    {
        return Err(format!(
            "reference_ellipsoid_name {ename:?} is not WGS84 or GRS80, so the datum shift is unknown"
        ));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cf_datum_and_ellipsoid_name_classifiers() {
        assert!(is_wgs84_like_datum_name(""));
        assert!(is_wgs84_like_datum_name("unknown"));
        assert!(is_wgs84_like_datum_name("unnamed"));
        assert!(is_wgs84_like_datum_name("WGS_1984"));
        assert!(is_wgs84_like_datum_name("North American Datum 1983"));
        assert!(is_wgs84_like_datum_name("ETRS89"));
        assert!(is_wgs84_like_datum_name("GDA2020"));
        assert!(is_wgs84_like_datum_name("PZ-90"));
        assert!(is_wgs84_like_datum_name("MAGNA-SIRGAS"));
        // CF-only aliases do not force WKT authority validation to treat them as Wgs84Like.
        assert!(is_wgs84_like_datum_name("GRS80"));
        assert_eq!(classify_datum_name("GRS80"), None);
        assert!(!is_wgs84_like_datum_name("North American Datum 1927"));
        assert!(!is_wgs84_like_datum_name("OSGB_1936"));
        assert!(!is_wgs84_like_datum_name("European Datum 1950"));
        assert!(!is_wgs84_like_datum_name("Unknown Historical Datum"));

        assert!(is_wgs84_like_ellipsoid_name(""));
        assert!(is_wgs84_like_ellipsoid_name("WGS 84"));
        assert!(is_wgs84_like_ellipsoid_name("GRS_1980"));
        assert!(is_wgs84_like_ellipsoid_name("GRS 80"));
        assert!(is_wgs84_like_ellipsoid_name("Normal Sphere"));
        assert!(!is_wgs84_like_ellipsoid_name("unknown"));
        assert!(!is_wgs84_like_ellipsoid_name("Clarke 1866"));
        assert!(!is_wgs84_like_ellipsoid_name("Bessel 1841"));
    }

    #[test]
    fn cf_datum_gate_handles_sphere_endpoint_and_zero_towgs84() {
        // CF sphere gate uses half-open `6.35e6..6.40e6`.
        let sphere_ok = Ellipsoid::sphere(6_371_229.0);
        assert!(
            resolve_cf_datum(
                sphere_ok,
                CfDatumDeclaration {
                    horizontal_datum_name: None,
                    reference_ellipsoid_name: None,
                    has_numeric_ellipsoid: true,
                    towgs84: None,
                },
            )
            .unwrap()
            .is_none()
        );

        let sphere_upper_edge = Ellipsoid::sphere(6_400_000.0);
        assert!(
            resolve_cf_datum(
                sphere_upper_edge,
                CfDatumDeclaration {
                    horizontal_datum_name: None,
                    reference_ellipsoid_name: None,
                    has_numeric_ellipsoid: true,
                    towgs84: None,
                },
            )
            .is_err()
        );

        // Zero towgs84 on a historical ellipsoid still produces a Helmert transform (ellipsoid shift).
        let clarke66 = Ellipsoid::new(6_378_206.4, 294.978_698_213_898_2);
        let shift = resolve_cf_datum(
            clarke66,
            CfDatumDeclaration {
                horizontal_datum_name: Some("NAD27"),
                reference_ellipsoid_name: Some("Clarke 1866"),
                has_numeric_ellipsoid: true,
                towgs84: Some(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            },
        )
        .unwrap();
        assert!(shift.is_some());

        // Zero towgs84 on WGS84 elides the shift.
        let elided = resolve_cf_datum(
            Ellipsoid::WGS84,
            CfDatumDeclaration {
                horizontal_datum_name: Some("WGS 84"),
                reference_ellipsoid_name: None,
                has_numeric_ellipsoid: true,
                towgs84: Some(&[0.0, 0.0, 0.0]),
            },
        )
        .unwrap();
        assert!(elided.is_none());
    }
}
