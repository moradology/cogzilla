use cogzilla_raster::{Affine2D, Bounds, Crs};
use cogzilla_raster::{GcpPoly, GeoKeys};
use thiserror::Error;

use crate::ellipsoid::{
    AlbersEqualArea, CylindricalEqualArea, Ellipsoid, EqualEarth, Equirectangular, Geostationary,
    HelmertTransform, HotineObliqueMercator, HotineObliqueMercatorParams, Krovak,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Mollweide, ObliqueStereographic,
    PolarStereographic, RotatedPole, Sinusoidal, SwissObliqueMercator, TransverseMercator,
};
use crate::epsg_def::{EpsgDef, Method, unit_metres};
use crate::mercator::{
    ORIGIN_SHIFT, TileCoord, lonlat_deg_to_mercator, lonlat_deg_to_mercator_checked,
    mercator_to_lonlat_deg, mercator_to_lonlat_rad, tile_bounds_3857,
};
pub use crate::zoom::{EdgeBoundsAcc, walk_edge_bounds};
use crate::zoom::{
    CELL0_CRS84, CELL0_MERC, MAX_Z_CRS84, MAX_Z_MERC, warped_diagonal_res, zoom_range_from_res,
};

pub use cogzilla_raster::ErrorKind;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ProjError {
    #[error("unsupported CRS: {reason} (GeoKeys: projected={projected:?}, geographic={geographic:?}, coord_trans={coord_trans:?})")]
    UnsupportedCrs {
        reason: String,
        projected: Option<u16>,
        geographic: Option<u16>,
        coord_trans: Option<u16>,
    },
    #[error("unsupported CRS '{input}': {reason}")]
    InvalidCrsString { input: String, reason: String },
}

impl ProjError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::UnsupportedCrs { .. } => ErrorKind::Unsupported,
            Self::InvalidCrsString { .. } => ErrorKind::InvalidInput,
        }
    }
}

/// Canonical longitude wrapping and global half-cell antimeridian clamp parameters for a
/// geographic or rotated-pole raster extent.
///
/// Unifies `0..360` wrapping (`wrap_lo`), west-antimeridian negative `[-360..0]` wrapping
/// (`wrap_hi`), and the `#862` half-cell antimeridian clamp (`global`) for pixel-centered
/// global grids (e.g. 0.25° GFS `[-180.125, 179.875]`) so tile, bbox, preview, point, Zarr,
/// and statistics pipelines share one source of truth.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LonDomain {
    /// When `Some(lo)`, longitudes `< lo` are wrapped by `+360.0` (e.g. `0..360` grids).
    pub wrap_lo: Option<f64>,
    /// When `Some(hi)`, longitudes `> hi` are wrapped by `-360.0` (e.g. `[-190, -170]` grids).
    pub wrap_hi: Option<f64>,
    /// When `Some((lo, hi, px_w))`, the raster spans a full 360° globe (within half a pixel):
    /// longitudes wrap relative to the western edge. For pixel-centred antimeridian grids,
    /// a longitude in the half-cell overhang is clamped to the adjacent raster edge.
    pub global: Option<(f64, f64, f64)>,
}

impl LonDomain {
    /// No-op longitude domain for non-geographic CRS models or degenerate transforms.
    pub const NONE: Self = Self {
        wrap_lo: None,
        wrap_hi: None,
        global: None,
    };

    /// Derive longitude wrapping and global half-cell clamp parameters from a geographic or
    /// rotated-pole raster's outer longitude bounds `[lo, hi]` and pixel `width`.
    #[inline]
    pub fn from_bounds(lo: f64, hi: f64, width: u32) -> Self {
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        if !lo.is_finite() || !hi.is_finite() {
            return Self::NONE;
        }
        let px_w = ((hi - lo) / (width.max(1) as f64)).max(1e-6);
        let is_global = (hi - lo) >= 360.0 - 0.5 * px_w;
        Self {
            wrap_lo: (lo >= -px_w && hi > 180.0 + 1e-6).then_some(lo),
            wrap_hi: (lo < -180.0 - 1e-6 && hi <= px_w).then_some(hi),
            global: is_global.then_some((lo, hi, px_w)),
        }
    }

    /// Wrap and (for global grids) half-cell-clamp `lon` into this raster's longitude domain.
    ///
    /// Non-finite inputs are returned unchanged.
    #[inline(always)]
    pub fn wrap_lon_into_domain(&self, mut lon: f64) -> f64 {
        if !lon.is_finite() {
            return lon;
        }
        if let Some((lo, hi, px_w)) = self.global {
            // Pixel-centred grids can overhang the conventional antimeridian by half a cell.
            if lon > hi && lon <= hi + px_w && (hi - 180.0).abs() <= 0.5 * px_w {
                return hi - 1e-9;
            }
            if lon < lo && lon >= lo - px_w && (lo + 180.0).abs() <= 0.5 * px_w {
                return lo + 1e-9;
            }
            if lon < lo || lon >= hi {
                lon = (lo + (lon - lo).rem_euclid(360.0)).min(hi - 1e-9);
            }
        } else if let Some(lo) = self.wrap_lo && lon < lo {
            lon += 360.0;
        } else if let Some(hi) = self.wrap_hi && lon > hi {
            lon -= 360.0;
        }
        lon
    }
}

/// Closed-form source CRS model built once per COG from its GeoTIFF GeoKeys.
#[derive(Debug, Clone, PartialEq)]
pub enum CrsModel {
    Epsg3857,
    /// WGS84 Ellipsoidal World Mercator (`EPSG:3395`).
    WorldMercator,
    Geographic,
    TransverseMercator(TransverseMercator),
    Albers(AlbersEqualArea),
    LambertConformalConic(LambertConformalConic),
    PolarStereographic(PolarStereographic),
    Laea(LambertAzimuthalEqualArea),
    Sinusoidal(Sinusoidal),
    CylindricalEqualArea(CylindricalEqualArea),
    EqualEarth(EqualEarth),
    Mollweide(Mollweide),
    Equirectangular(Equirectangular),
    Mercator(Mercator),
    ObliqueStereographic(ObliqueStereographic),
    SwissObliqueMercator(SwissObliqueMercator),
    Geostationary(Geostationary),
    HotineObliqueMercator(HotineObliqueMercator),
    RotatedPole(RotatedPole),
    Krovak(Krovak),
    /// Any CRS defined on a non-WGS84 datum, bridged to WGS84 via a 7-parameter Helmert shift.
    DatumShifted {
        inner: Box<CrsModel>,
        helmert: HelmertTransform,
    },
}

/// Well-known projected EPSG codes outside the WGS84-like table:
/// Equirectangular, Mercator variants, Oblique Stereographic (Dutch RD New),
/// Swiss Oblique Mercator (LV95/LV03), British National Grid (OSGB36), and NAD27 UTM.
fn well_known_special_projected_epsg(code: u16) -> Option<CrsModel> {
    match code {
        // OSGB36 / British National Grid (Airy 1830 TM + EPSG:1314 Helmert)
        27700 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::TransverseMercator(TransverseMercator::new(
                Ellipsoid::AIRY_1830,
                -2.0,
                49.0,
                0.999_601_271_7,
                400_000.0,
                -100_000.0,
            ))),
            helmert: HelmertTransform::OSGB36_TO_WGS84,
        }),
        // Amersfoort / RD New (Dutch Oblique Stereographic + EPSG:15934 Helmert)
        28992 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::ObliqueStereographic(ObliqueStereographic::new(
                Ellipsoid::BESSEL_1841,
                52.156_160_555_555_55,
                5.387_638_888_888_89,
                0.999_907_9,
                155_000.0,
                463_000.0,
            ))),
            helmert: HelmertTransform::AMERSFOORT_TO_WGS84,
        }),
        // CH1903+ / LV95 (Swiss Oblique Mercator + EPSG:1676 Helmert)
        2056 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::SwissObliqueMercator(SwissObliqueMercator::new(
                Ellipsoid::BESSEL_1841,
                46.952_405_555_555_56,
                7.439_583_333_333_333,
                2_600_000.0,
                1_200_000.0,
            ))),
            helmert: HelmertTransform::CH1903_TO_WGS84,
        }),
        // CH1903 / LV03 (Swiss Oblique Mercator + EPSG:1676 Helmert)
        21781 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::SwissObliqueMercator(SwissObliqueMercator::new(
                Ellipsoid::BESSEL_1841,
                46.952_405_555_555_56,
                7.439_583_333_333_333,
                600_000.0,
                200_000.0,
            ))),
            helmert: HelmertTransform::CH1903_TO_WGS84,
        }),
        // NAD27 / UTM zones 1N–23N
        26701..=26723 => {
            let zone = (code - 26700) as u8;
            Some(CrsModel::DatumShifted {
                inner: Box::new(CrsModel::TransverseMercator(TransverseMercator::utm(
                    Ellipsoid::CLARKE_1866,
                    zone,
                    false,
                ))),
                helmert: HelmertTransform::NAD27_TO_WGS84,
            })
        }
        // S-JTSK / Krovak East North (Greenwich & Ferro)
        5514 | 5221 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Krovak(Krovak::sjtsk(true))),
            helmert: HelmertTransform::SJTSK_TO_WGS84,
        }),
        // S-JTSK / Krovak South-West (Greenwich & Ferro)
        5513 | 2065 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Krovak(Krovak::sjtsk(false))),
            helmert: HelmertTransform::SJTSK_TO_WGS84,
        }),
        // Kertau (RSO) / RSO Malaya (m) (Everest 1830 RSO 1969 + Kertau Helmert)
        3168 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::HotineObliqueMercator(HotineObliqueMercator::new(
                HotineObliqueMercatorParams {
                    ellip: Ellipsoid::EVEREST_1830_RSO,
                    lat0_deg: 4.0,
                    lonc_deg: 102.25,
                    alpha_deg: 323.025_790_5,
                    gamma_deg: 323.130_102_361_111_1,
                    k0: 0.999_84,
                    false_easting: 804_670.24,
                    false_northing: 0.0,
                    no_uoff: true,
                },
            ))),
            helmert: HelmertTransform::KERTAU_TO_WGS84,
        }),
        // Tananarive (Paris) / Laborde Grid approximation (Intl 1924 + Paris PM + Tananarive Helmert)
        29702 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::HotineObliqueMercator(HotineObliqueMercator::new(
                HotineObliqueMercatorParams {
                    ellip: Ellipsoid::INTL_1924,
                    lat0_deg: -18.9,
                    lonc_deg: 44.1 + (2.0 + 20.0 / 60.0 + 14.025 / 3600.0),
                    alpha_deg: 18.9,
                    gamma_deg: 18.9,
                    k0: 0.9995,
                    false_easting: 400_000.0,
                    false_northing: 800_000.0,
                    no_uoff: false,
                },
            ))),
            helmert: HelmertTransform::TANANARIVE_TO_WGS84,
        }),
        _ => None,
    }
}

/// Well-known geographic (degree-based) EPSG codes on non-WGS84 datums supported via Helmert shifts.
fn well_known_special_geographic_epsg(code: u16) -> Option<CrsModel> {
    match code {
        // OSGB36 Geographic
        4277 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Geographic),
            helmert: HelmertTransform::OSGB36_TO_WGS84,
        }),
        // Amersfoort Geographic
        4289 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Geographic),
            helmert: HelmertTransform::AMERSFOORT_TO_WGS84,
        }),
        // CH1903 / CH1903+ Geographic
        4149 | 4150 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Geographic),
            helmert: HelmertTransform::CH1903_TO_WGS84,
        }),
        // NAD27 Geographic (Clarke 1866 + EPSG:1173 CONUS Helmert)
        4267 => Some(CrsModel::DatumShifted {
            inner: Box::new(CrsModel::Geographic),
            helmert: HelmertTransform::NAD27_TO_WGS84,
        }),
        _ => None,
    }
}

/// Parse a CF/PROJ/WKT projected linear unit name (case-, underscore-, and hyphen-insensitive)
/// into metres per unit, returning `None` for unknown or angular units.
pub fn parse_linear_unit_metres(raw: &str) -> Option<f64> {
    let norm = raw.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    let norm: String = norm.split_whitespace().collect::<Vec<_>>().join(" ");
    match norm.as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => Some(1.0),
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => Some(1000.0),
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Some(0.01),
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Some(0.001),
        "dm" | "decimeter" | "decimeters" | "decimetre" | "decimetres" => Some(0.1),
        "ft" | "foot" | "feet" | "international foot" | "international feet"
        | "foot international" => Some(0.3048),
        "ftus" | "us survey foot" | "us survey feet" | "survey foot" | "survey feet"
        | "foot us" | "us foot" | "us feet" | "us ft" | "ft us" => Some(1200.0 / 3937.0),
        "mi" | "mile" | "miles" | "statute mile" | "international mile" => Some(1609.344),
        "yd" | "yard" | "yards" | "international yard" => Some(0.9144),
        _ => None,
    }
}

impl CrsModel {
    /// Returns `true` for geographic (degree-based) CRSes, including datum-shifted geographic
    /// CRSes such as NAD27 (`EPSG:4267`), OSGB36 (`EPSG:4277`), Amersfoort (`EPSG:4289`), and
    /// CH1903 (`EPSG:4149`/`4150`).
    #[inline]
    pub fn is_geographic(&self) -> bool {
        matches!(self.unshifted(), Self::Geographic)
    }

    /// Returns `true` only for unshifted WGS84 degrees, i.e. coordinates that need no datum
    /// transform to become WGS84 lon/lat. Datum-shifted geographic CRSes (such as NAD27,
    /// OSGB36, Amersfoort, and CH1903) return `false`.
    #[inline]
    pub fn is_wgs84_degrees(&self) -> bool {
        matches!(self, Self::Geographic)
    }

    /// Returns `true` for Web Mercator (`EPSG:3857`), including any datum-shifted wrapper.
    #[inline]
    pub fn is_web_mercator(&self) -> bool {
        matches!(self.unshifted(), Self::Epsg3857)
    }

    /// Unwrap any outer `DatumShifted` wrapper to inspect the underlying projection model.
    #[inline]
    pub fn unshifted(&self) -> &Self {
        match self {
            Self::DatumShifted { inner, .. } => inner.unshifted(),
            other => other,
        }
    }

    /// Return the canonical EPSG code for this CRS, if it corresponds to a known EPSG
    /// definition.
    ///
    /// Fast-paths `EPSG:4326` (`Geographic`), `EPSG:3857` (`Epsg3857`), `EPSG:3395`
    /// (`WorldMercator`), and all 120 WGS84 UTM zones (`32601..=32660` / `32701..=32760`),
    /// then checks special datum-shifted / cylindrical EPSG codes and the built-in 3,285-entry
    /// projected EPSG table (including `3035`, `3413`, `3031`, `2154`, `6933`, etc.).
    /// Returns `None` for custom or user-defined projections with no matching EPSG entry.
    pub fn epsg(&self) -> Option<u16> {
        match self {
            Self::Geographic => Some(4326),
            Self::Epsg3857 => Some(3857),
            Self::WorldMercator => Some(3395),
            Self::TransverseMercator(tm) => {
                if let Some(code) = utm_wgs84_epsg(tm) {
                    return Some(code);
                }
                lookup_epsg_table(self)
            }
            Self::LambertConformalConic(_)
            | Self::Albers(_)
            | Self::PolarStereographic(_)
            | Self::Laea(_)
            | Self::Sinusoidal(_)
            | Self::CylindricalEqualArea(_)
            | Self::EqualEarth(_)
            | Self::HotineObliqueMercator(_) => lookup_epsg_table(self),
            Self::Equirectangular(_) | Self::Mercator(_) | Self::DatumShifted { .. } => {
                lookup_special_epsg(self).or_else(|| crate::epsg_extended::reverse_lookup(self))
            }
            Self::ObliqueStereographic(_) | Self::SwissObliqueMercator(_) => {
                crate::epsg_extended::reverse_lookup(self)
            }
            Self::Geostationary(_)
            | Self::RotatedPole(_)
            | Self::Krovak(_)
            | Self::Mollweide(_) => None,
        }
    }

    /// Canonical World Mollweide (`ESRI:54009`) model on the WGS84 semi-major axis.
    #[inline]
    pub fn world_mollweide() -> Self {
        Self::Mollweide(Mollweide::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0))
    }

    /// Construct a `CrsModel` from a canonical [`Crs`] identifier (EPSG code, WKT1/WKT2, or PROJ4).
    ///
    /// - [`Crs::Epsg`] resolves via [`Self::from_epsg`] (plus legacy `EPSG:900913` -> `Epsg3857`).
    /// - [`Crs::Wkt`] extracts the top-level EPSG authority code via
    ///   [`crate::extract_epsg_from_wkt`] and resolves it with [`Self::from_epsg`].
    /// - [`Crs::Proj4`] delegates to [`Self::from_user_str`].
    pub fn from_crs(crs: &Crs) -> Result<Self, ProjError> {
        match crs {
            Crs::Epsg(900913) => Ok(Self::Epsg3857),
            Crs::Epsg(code) => {
                let code16 = u16::try_from(*code).map_err(|_| ProjError::UnsupportedCrs {
                    reason: format!("EPSG:{code} is not in the supported list"),
                    projected: None,
                    geographic: None,
                    coord_trans: None,
                })?;
                Self::from_epsg(code16)
            }
            Crs::Wkt(wkt) => Self::from_wkt(wkt).map(|(model, _)| model),
            Crs::Proj4(proj) => Self::from_user_str(proj).map(|(model, _)| model),
        }
    }

    /// Return the canonical [`Crs`] (`Crs::Epsg`) for this model, if it corresponds to a known
    /// EPSG definition (see [`Self::epsg`]).
    #[inline]
    pub fn to_crs(&self) -> Option<Crs> {
        self.epsg().map(|code| Crs::Epsg(u32::from(code)))
    }

    /// Construct a `CrsModel` directly from an EPSG code (supporting `4326`, `4979`, `3857`, all
    /// 270+ WGS84-compatible geographic codes, 3,260+ projected EPSG codes, plus Equirectangular,
    /// Mercator variants, Oblique Stereographic, Swiss LV95/LV03, OSGB36 BNG, and NAD27).
    pub fn from_epsg(code: u16) -> Result<Self, ProjError> {
        if matches!(code, 4326 | 4979)
            || crate::epsg_table::WGS84_LIKE_GCS.binary_search(&code).is_ok()
        {
            return Ok(Self::Geographic);
        }
        if matches!(code, 3857 | 3785) {
            return Ok(Self::Epsg3857);
        }
        if code == 3395 {
            return Ok(Self::WorldMercator);
        }
        if let Some(model) = well_known_special_projected_epsg(code)
            .or_else(|| well_known_special_geographic_epsg(code))
        {
            return Ok(model);
        }
        if let Some(def) = crate::epsg::lookup(code) {
            return Ok(def.to_model());
        }
        if let Some((model, _unit)) = crate::epsg_extended::lookup_projected(code) {
            return Ok(model);
        }
        if let Some(model) = crate::epsg_extended::lookup_geographic(code) {
            return Ok(model);
        }
        Err(ProjError::UnsupportedCrs {
            reason: format!("EPSG:{code} is not in the supported list"),
            projected: Some(code),
            geographic: None,
            coord_trans: None,
        })
    }

    /// Linear unit conversion factor to metres (`1.0` for metre-based and geographic CRSes;
    /// `0.3048` / `1200/3937` for international/US survey foot projected CRSes).
    #[inline]
    pub fn linear_unit_metres(&self) -> f64 {
        macro_rules! unit_of {
            ($($V:ident),+ $(,)?) => {
                match self {
                    $(Self::$V(p) => p.unit,)+
                    Self::DatumShifted { inner, .. } => inner.linear_unit_metres(),
                    Self::Epsg3857 | Self::WorldMercator | Self::Geographic | Self::RotatedPole(_) => 1.0,
                }
            };
        }
        unit_of!(
            TransverseMercator, Albers, LambertConformalConic, PolarStereographic, Laea,
            Sinusoidal, CylindricalEqualArea, EqualEarth, Mollweide, Equirectangular,
            Mercator, ObliqueStereographic, SwissObliqueMercator, Geostationary,
            HotineObliqueMercator, Krovak,
        )
    }

    /// Return a copy of this CRS rescaled to `new_unit` metres per projected coordinate unit,
    /// converting `false_easting` and `false_northing` proportionally. Geographic and rotated-pole
    /// CRSes are returned unchanged.
    pub fn with_linear_unit(self, new_unit: f64) -> Self {
        let scale = |fe: &mut f64, fn_: &mut f64, old_unit: &mut f64| {
            let ratio = *old_unit / new_unit;
            *fe *= ratio;
            *fn_ *= ratio;
            *old_unit = new_unit;
        };
        macro_rules! rescale {
            ($($V:ident),+ $(,)?) => {
                match self {
                    Self::Epsg3857 if (new_unit - 1.0).abs() >= 1e-9 => {
                        let mut m = Mercator::new_1sp(Ellipsoid::sphere(6_378_137.0), 0.0, 1.0, 0.0, 0.0);
                        m.unit = new_unit;
                        Self::Mercator(m)
                    }
                    Self::WorldMercator if (new_unit - 1.0).abs() >= 1e-9 => {
                        let mut m = Mercator::new_1sp(Ellipsoid::WGS84, 0.0, 1.0, 0.0, 0.0);
                        m.unit = new_unit;
                        Self::Mercator(m)
                    }
                    Self::Epsg3857 | Self::WorldMercator | Self::Geographic | Self::RotatedPole(_) => self,
                    $(Self::$V(mut p) => {
                        scale(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
                        Self::$V(p)
                    })+
                    Self::DatumShifted { inner, helmert } => Self::DatumShifted {
                        inner: Box::new(inner.with_linear_unit(new_unit)),
                        helmert,
                    },
                }
            };
        }
        rescale!(
            TransverseMercator, Albers, LambertConformalConic, PolarStereographic, Laea,
            Sinusoidal, CylindricalEqualArea, EqualEarth, Mollweide, Equirectangular,
            Mercator, ObliqueStereographic, SwissObliqueMercator, Geostationary,
            HotineObliqueMercator, Krovak,
        )
    }

    /// Approximate metadata reconciliation check for comparing two CRS declarations from the same
    /// dataset (for example, WKT vs. PROJJSON or authority-less extension parameters).
    ///
    /// Returns `true` when `self == other`, or when both are unshifted `Geostationary` /
    /// `Mollweide` models whose physical parameters agree within standard metadata rounding
    /// tolerances (1 m on semi-axes / satellite height / metre-scaled offsets, `1e-3°` on wrapped
    /// central meridian, `1e-6` relative linear unit difference, and identical sweep axis).
    pub fn compatible_for_metadata(&self, other: &Self) -> bool {
        if self == other {
            return true;
        }
        let ang_close = |r1: f64, r2: f64| {
            let mut d = (r1.to_degrees() - r2.to_degrees()) % 360.0;
            if d > 180.0 {
                d -= 360.0;
            } else if d < -180.0 {
                d += 360.0;
            }
            d.abs() <= 1e-3
        };
        match (self, other) {
            (Self::Geostationary(ga), Self::Geostationary(gb)) => {
                ga.sweep == gb.sweep
                    && (ga.h - gb.h).abs() <= 1.0
                    && (ga.a - gb.a).abs() <= 1.0
                    && (ga.b - gb.b).abs() <= 1.0
                    && ang_close(ga.lon0, gb.lon0)
                    && (ga.false_easting * ga.unit - gb.false_easting * gb.unit).abs() <= 1.0
                    && (ga.false_northing * ga.unit - gb.false_northing * gb.unit).abs() <= 1.0
                    && (ga.unit - gb.unit).abs() / ga.unit.max(gb.unit) <= 1e-6
            }
            (Self::Mollweide(ma), Self::Mollweide(mb)) => {
                (ma.a - mb.a).abs() <= 1.0
                    && ang_close(ma.lon0, mb.lon0)
                    && (ma.false_easting * ma.unit - mb.false_easting * mb.unit).abs() <= 1.0
                    && (ma.false_northing * ma.unit - mb.false_northing * mb.unit).abs() <= 1.0
                    && (ma.unit - mb.unit).abs() / ma.unit.max(mb.unit) <= 1e-6
            }
            _ => false,
        }
    }

    /// Anything this crate cannot place correctly is an error. Coordinates are
    /// treated as WGS84 with no datum shift, so a CRS is only accepted when its
    /// datum is WGS84 or one that agrees with it to about two metres (NAD83,
    /// ETRS89, GDA94 and similar). A file on NAD27 or OSGB36 would otherwise be
    /// drawn tens to hundreds of metres out of place with no warning.
    pub fn from_geo_keys(gk: &GeoKeys) -> Result<Self, ProjError> {
        let unsupported = |reason: &str| ProjError::UnsupportedCrs {
            reason: reason.to_string(),
            projected: gk.projected_cs_type,
            geographic: gk.geographic_type,
            coord_trans: gk.proj_coord_trans,
        };

        if matches!(gk.geog_angular_units, Some(u) if u != 9102) {
            return Err(unsupported("angular units other than degrees"));
        }
        let pm_ok = match gk.projected_cs_type {
            Some(2065 | 5221) => {
                matches!(gk.prime_meridian, None | Some(8901 | 8909 | 32767))
                    && !matches!(
                        gk.prime_meridian_long,
                        Some(lon) if !lon.is_finite()
                            || (lon.abs() > 1e-9 && (lon + 17.666_666_666_666_668).abs() > 1e-4)
                    )
            }
            Some(29702) => {
                matches!(gk.prime_meridian, None | Some(8901 | 8903 | 32767))
                    && !matches!(
                        gk.prime_meridian_long,
                        Some(lon) if !lon.is_finite()
                            || (lon.abs() > 1e-9 && (lon - 2.337_229_17).abs() > 1e-4)
                    )
            }
            _ => {
                matches!(gk.prime_meridian, None | Some(8901 | 32767))
                    && !matches!(gk.prime_meridian_long, Some(lon) if !lon.is_finite() || lon.abs() > 1e-9)
            }
        };
        if !pm_ok {
            return Err(unsupported("prime meridian other than Greenwich"));
        }

        // 1. ProjectedCSTypeGeoKey EPSG codes. A code fixes the datum, projection
        //    and units by definition, unless ProjLinearUnitsGeoKey (3076) explicitly
        //    overrides the linear unit with a conflicting code.
        match gk.projected_cs_type {
            Some(3857 | 3785) => {
                if matches!(gk.proj_linear_units, Some(u) if u != 9001 && u != 32767) {
                    return Err(unsupported("EPSG:3857 with non-metre linear units override"));
                }
                return Ok(Self::Epsg3857);
            }
            Some(3395) => {
                if matches!(gk.proj_linear_units, Some(u) if u != 9001 && u != 32767) {
                    return Err(unsupported("EPSG:3395 with non-metre linear units override"));
                }
                return Ok(Self::WorldMercator);
            }
            // User-defined: described by the parameter keys below.
            Some(32767) | None => {}
            Some(code) => {
                if let Some(model) = well_known_special_projected_epsg(code) {
                    if matches!(gk.proj_linear_units, Some(u) if u != 9001 && u != 32767) {
                        return Err(unsupported(
                            "projected CRS linear units override conflicts with EPSG definition",
                        ));
                    }
                    return Ok(model);
                }
                if let Some(def) = crate::epsg::lookup(code) {
                    let expected_unit = match def.unit {
                        0 => 9001,
                        1 => 9002,
                        2 => 9003,
                        _ => 0,
                    };
                    if matches!(gk.proj_linear_units, Some(u) if u != expected_unit && u != 32767)
                    {
                        return Err(unsupported(
                            "projected CRS linear units override conflicts with EPSG definition",
                        ));
                    }
                    return Ok(def.to_model());
                }
                if let Some((model, unit_id)) = crate::epsg_extended::lookup_projected(code) {
                    let expected_unit = match unit_id {
                        0 => 9001,
                        1 => 9002,
                        2 => 9003,
                        _ => 0,
                    };
                    if matches!(gk.proj_linear_units, Some(u) if u != expected_unit && u != 32767)
                    {
                        return Err(unsupported(
                            "projected CRS linear units override conflicts with EPSG definition",
                        ));
                    }
                    return Ok(model);
                }
                // Parameter keys beside an unknown code cannot vouch for its datum.
                return Err(unsupported("projected CRS code is not in the supported list"));
            }
        }

        // Geographic CRS on a supported shifted datum (e.g. NAD27 4267, OSGB36 4277, Amersfoort 4289, CH1903 4149/4150).
        if gk.proj_coord_trans.is_none()
            && (gk.model_type == Some(2) || (gk.model_type.is_none() && gk.geographic_type.is_some()))
            && let Some(gcs) = gk.geographic_type
        {
            if let Some(model) = well_known_special_geographic_epsg(gcs) {
                return Ok(model);
            }
            if let Some(model) = crate::epsg_extended::lookup_geographic(gcs) {
                return Ok(model);
            }
        }

        let has_real_projection_code = matches!(gk.projection_code, Some(c) if c != 32767);
        if has_real_projection_code && gk.proj_coord_trans.is_none() {
            return Err(unsupported(
                "ProjectionGeoKey (3074) code is not directly supported without ProjCoordTransGeoKey",
            ));
        }

        let esri_pe_wkt = if gk.proj_coord_trans.is_none()
            && !has_real_projection_code
            && gk.model_type != Some(2)
        {
            gk.pcs_citation
                .as_deref()
                .and_then(extract_esri_pe_wkt)
                .or_else(|| gk.gt_citation.as_deref().and_then(extract_esri_pe_wkt))
        } else {
            None
        };
        let sphere_ok =
            matches!(gk.proj_coord_trans, Some(7 | 10 | 17 | 24 | 28)) || esri_pe_wkt.is_some();
        let ellip = Self::wgs84_compatible_ellipsoid(gk, sphere_ok).map_err(unsupported)?;

        // 2. User-defined projection parameters via ProjCoordTransGeoKey.
        if let Some(ct) = gk.proj_coord_trans {
            let unit = match gk.proj_linear_units {
                None | Some(9001) => 1.0,
                Some(9002) => 0.3048,
                Some(9003) => 1200.0 / 3937.0,
                Some(_) => return Err(unsupported("linear units other than metres or feet")),
            };
            let missing = |what: &str| unsupported(&format!("{what} is missing"));
            let require_finite = |v: f64, what: &str| -> Result<f64, ProjError> {
                if v.is_finite() {
                    Ok(v)
                } else {
                    Err(unsupported(&format!("{what} must be finite")))
                }
            };
            let require_lat = |v: f64, open_poles: bool, what: &str| -> Result<f64, ProjError> {
                let valid = if open_poles {
                    v.is_finite() && v.abs() < 90.0 - 1e-9
                } else {
                    v.is_finite() && v.abs() <= 90.0
                };
                if valid {
                    Ok(v)
                } else {
                    Err(unsupported(&format!("{what} out of range")))
                }
            };
            let require_scale = |v: f64| -> Result<f64, ProjError> {
                if v.is_finite() && v > 0.0 {
                    Ok(v)
                } else {
                    Err(unsupported("scale factor must be finite and positive"))
                }
            };
            let req_finite = |v: Option<f64>, what: &str| {
                require_finite(v.ok_or_else(|| missing(what))?, what)
            };
            let req_lat = |v: Option<f64>, open_poles: bool, what: &str| {
                require_lat(v.ok_or_else(|| missing(what))?, open_poles, what)
            };
            let req_parallels = |open_poles: bool, name: &str| -> Result<(f64, f64), ProjError> {
                let p1 = require_lat(
                    gk.std_parallel_1.ok_or_else(|| missing("standard parallel"))?,
                    open_poles,
                    "standard parallel 1",
                )?;
                let p2 = require_lat(
                    gk.std_parallel_2.unwrap_or(p1),
                    open_poles,
                    "standard parallel 2",
                )?;
                if (p1 + p2).abs() < 1e-9 {
                    return Err(unsupported(&format!(
                        "{name} standard parallels are symmetric across the equator"
                    )));
                }
                Ok((p1, p2))
            };
            let lon0 = gk.false_origin_long.or(gk.nat_origin_long).or(gk.center_long);
            let lat0 = gk.false_origin_lat.or(gk.nat_origin_lat).or(gk.center_lat);
            let fe = require_finite(
                gk.false_origin_easting
                    .or(gk.false_easting)
                    .or(gk.center_easting)
                    .unwrap_or(0.0),
                "false easting",
            )?;
            let fn_m = require_finite(
                gk.false_origin_northing
                    .or(gk.false_northing)
                    .or(gk.center_northing)
                    .unwrap_or(0.0),
                "false northing",
            )?;
            let default_k0 = || require_scale(gk.scale_at_nat_origin.unwrap_or(1.0));
            let build = |method: crate::epsg_extended::ExtMethod, p: [f64; 7]| {
                Ok(build_projected_model_in_crs_units(method, ellip, unit, &p))
            };
            use crate::epsg_extended::ExtMethod as M;
            return match ct {
                // CT_TransverseMercator
                1 => {
                    let lon0 = req_finite(lon0, "central meridian")?;
                    let lat0 = require_lat(lat0.unwrap_or(0.0), false, "latitude of origin")?;
                    build(M::Tm, [lat0, lon0, default_k0()?, fe, fn_m, 0.0, 0.0])
                }
                // CT_LambertConfConic_2SP
                8 => {
                    let (p1, p2) = req_parallels(true, "LCC")?;
                    let lat0 = req_lat(lat0, true, "latitude of origin")?;
                    let lon0 = req_finite(lon0, "central meridian")?;
                    build(M::Lcc2sp, [p1, p2, lat0, lon0, fe, fn_m, 0.0])
                }
                // CT_LambertConfConic_1SP (CT_LambertConfConic_Helmert)
                9 => {
                    let lat0 = req_lat(lat0, true, "latitude of origin")?;
                    if lat0.abs() < 1e-9 {
                        return Err(unsupported("LCC 1SP latitude of origin cannot be zero"));
                    }
                    let lon0 = req_finite(lon0, "central meridian")?;
                    build(M::Lcc1sp, [lat0, lon0, default_k0()?, fe, fn_m, 0.0, 0.0])
                }
                // CT_AlbersEqualArea
                11 => {
                    let (p1, p2) = req_parallels(false, "Albers")?;
                    let lat0 = req_lat(lat0, false, "latitude of origin")?;
                    let lon0 = req_finite(lon0, "central meridian")?;
                    build(M::Albers, [p1, p2, lat0, lon0, fe, fn_m, 0.0])
                }
                // CT_PolarStereographic. GDAL writes the latitude of true scale as
                // the natural origin latitude and the central meridian as the
                // "straight vertical pole longitude".
                15 => {
                    let lat_ts = req_lat(
                        gk.nat_origin_lat.or(gk.std_parallel_1),
                        false,
                        "latitude of true scale",
                    )?;
                    let lon0 = req_finite(
                        gk.straight_vert_pole_long
                            .or(gk.nat_origin_long)
                            .or(gk.center_long),
                        "central meridian",
                    )?;
                    let k0 = default_k0()?;
                    if lat_ts.abs() > 90.0 - 1e-9 {
                        build(M::PolarK, [lat_ts, k0, lon0, fe, fn_m, 0.0, 0.0])
                    } else if (k0 - 1.0).abs() > 1e-12 {
                        Err(unsupported(
                            "polar stereographic with both a latitude of true scale and a scale factor",
                        ))
                    } else {
                        build(M::PolarTs, [lat_ts, lon0, fe, fn_m, 0.0, 0.0, 0.0])
                    }
                }
                // CT_LambertAzimEqualArea
                10 => {
                    let lat0 = req_lat(
                        gk.center_lat.or(gk.nat_origin_lat),
                        false,
                        "latitude of origin",
                    )?;
                    let lon0 = req_finite(
                        gk.center_long.or(gk.nat_origin_long),
                        "central meridian",
                    )?;
                    build(M::Laea, [lat0, lon0, fe, fn_m, 0.0, 0.0, 0.0])
                }
                // CT_Sinusoidal
                24 => {
                    let lon0 = req_finite(
                        gk.center_long.or(gk.nat_origin_long),
                        "central meridian",
                    )?;
                    build(M::Sinusoidal, [lon0, fe, fn_m, 0.0, 0.0, 0.0, 0.0])
                }
                // CT_CylindricalEqualArea
                28 => {
                    let lat_ts = require_lat(
                        gk.std_parallel_1.or(gk.nat_origin_lat).unwrap_or(0.0),
                        true,
                        "standard parallel",
                    )?;
                    let lon0 = require_finite(
                        gk.nat_origin_long.or(gk.center_long).unwrap_or(0.0),
                        "central meridian",
                    )?;
                    build(M::Cea, [lat_ts, lon0, fe, fn_m, 0.0, 0.0, 0.0])
                }
                // CT_Mercator (1SP / 2SP)
                7 => {
                    let lon0 = require_finite(lon0.unwrap_or(0.0), "central meridian")?;
                    let lat_ts_opt = gk.std_parallel_1.or_else(|| {
                        gk.nat_origin_lat.filter(|v| v.abs() > 1e-9)
                    });
                    if let Some(lat_ts_raw) = lat_ts_opt {
                        let lat_ts = require_lat(lat_ts_raw, true, "standard parallel")?;
                        build(M::Merc2sp, [lat_ts, lon0, fe, fn_m, 0.0, 0.0, 0.0])
                    } else {
                        build(M::Merc1sp, [lon0, default_k0()?, fe, fn_m, 0.0, 0.0, 0.0])
                    }
                }
                // CT_ObliqueStereographic
                16 => {
                    let lat0 = req_lat(lat0, true, "latitude of origin")?;
                    let lon0 = req_finite(lon0, "central meridian")?;
                    build(M::ObliqueStere, [lat0, lon0, default_k0()?, fe, fn_m, 0.0, 0.0])
                }
                // CT_Equirectangular
                17 => {
                    let lat_ts = require_lat(
                        gk.std_parallel_1.unwrap_or(0.0),
                        true,
                        "standard parallel",
                    )?;
                    let lat0 = require_lat(lat0.unwrap_or(0.0), false, "latitude of origin")?;
                    let lon0 = require_finite(lon0.unwrap_or(0.0), "central meridian")?;
                    build(M::Eqc, [lat_ts, lat0, lon0, fe, fn_m, 0.0, 0.0])
                }
                // CT_ObliqueMercator (3 / 9812 Variant A, 9815 Variant B)
                3 | 9812 | 9815 => {
                    let lat0 = req_lat(
                        gk.center_lat.or(gk.nat_origin_lat),
                        true,
                        "latitude of center",
                    )?;
                    let lonc = req_finite(
                        gk.center_long.or(gk.nat_origin_long),
                        "longitude of center",
                    )?;
                    let alpha = req_finite(gk.azimuth_angle, "azimuth angle")?;
                    let gamma = require_finite(
                        gk.rectified_grid_angle.unwrap_or(alpha),
                        "rectified grid angle",
                    )?;
                    let k0 = require_scale(
                        gk.scale_at_center
                            .or(gk.scale_at_nat_origin)
                            .unwrap_or(1.0),
                    )?;
                    let no_uoff = match ct {
                        9812 => true,
                        9815 => false,
                        _ => gk.center_easting.is_none() && gk.center_northing.is_none(),
                    };
                    let method = if no_uoff { M::OmercA } else { M::OmercB };
                    build(method, [lat0, lonc, alpha, gamma, k0, fe, fn_m])
                }
                _ => Err(unsupported("projection method is not implemented")),
            };
        }

        // 2b. ESRI PE String fallback in PCSCitationGeoKey (3073) or GTCitationGeoKey (1026).
        // GDAL encodes projections without an EPSG code or GeoTIFF CT method (notably ESRI:54009
        // World Mollweide) with GTModelTypeGeoKey=32767, no ProjectedCSTypeGeoKey /
        // ProjCoordTransGeoKey, and `ESRI PE String = PROJCS[...]` in GeoAsciiParamsTag (34737).
        if let Some(pe_wkt) = esri_pe_wkt {
            let (model, _code) =
                Self::from_wkt(pe_wkt).map_err(|e| unsupported(&e.to_string()))?;
            if let Some(u_code) = gk.proj_linear_units
                && u_code != 32767
            {
                let gk_unit = match u_code {
                    9001 => 1.0,
                    9002 => 0.3048,
                    9003 => 1200.0 / 3937.0,
                    9036 => 1000.0,
                    _ => {
                        return Err(unsupported(
                            "linear units other than metres, kilometres, or feet",
                        ));
                    }
                };
                let model_unit = model.linear_unit_metres();
                if (gk_unit - model_unit).abs() / gk_unit.max(model_unit) > 1e-6 {
                    return Err(unsupported(
                        "projected CRS linear units override conflicts with ESRI PE String",
                    ));
                }
            }
            if gk.semi_major_axis.is_some()
                || gk.semi_minor_axis.is_some()
                || gk.inv_flattening.is_some()
                || gk.ellipsoid.is_some()
            {
                let conflict = match model {
                    Self::Mollweide(ref m) => (m.a - ellip.a).abs() > 1.0,
                    Self::Geostationary(ref g) => {
                        let ellip_b = ellip.a * (1.0 - ellip.f);
                        (g.a - ellip.a).abs() > 1.0 || (g.b - ellip_b).abs() > 1.0
                    }
                    _ => false,
                };
                if conflict {
                    return Err(unsupported(
                        "GeoKeys ellipsoid conflicts with ESRI PE String ellipsoid",
                    ));
                }
            }
            return Ok(model);
        }

        // 3. Geographic CRS in degrees.
        if gk.model_type == Some(2) || (gk.model_type.is_none() && gk.geographic_type.is_some()) {
            return Ok(Self::Geographic);
        }

        Err(unsupported("no recognizable CRS definition"))
    }

    /// The ellipsoid for a user-defined or geographic CRS, or the reason its
    /// datum cannot be treated as WGS84.
    fn wgs84_compatible_ellipsoid(
        gk: &GeoKeys,
        sphere_ok: bool,
    ) -> Result<Ellipsoid, &'static str> {
        use crate::epsg_table::{WGS84_LIKE_DATUM, WGS84_LIKE_GCS};
        const DATUM: &str = "datum is not WGS84 or one equivalent to it within about 2 m";
        const ELLIPSOID: &str = "ellipsoid is not WGS84 or GRS80, so the datum shift is unknown";
        match gk.geographic_type {
            Some(4326) => return Ok(Ellipsoid::WGS84),
            Some(32767) | None => {}
            Some(code) if WGS84_LIKE_GCS.binary_search(&code).is_ok() => {
                return Ok(Ellipsoid::GRS80);
            }
            Some(_) => return Err(DATUM),
        }
        if matches!(gk.geodetic_datum, Some(d) if d != 32767 && WGS84_LIKE_DATUM.binary_search(&d).is_err())
        {
            return Err(DATUM);
        }
        // A sphere is stored as equal axes or as zero inverse flattening.
        let inv_f = match (gk.semi_major_axis, gk.semi_minor_axis, gk.inv_flattening) {
            (_, _, Some(inv_f)) => Some(inv_f),
            (Some(a), Some(b), None) if a > 0.0 && b > 0.0 => {
                Some(if (a - b).abs() < 1e-6 { 0.0 } else { a / (a - b) })
            }
            _ => None,
        };
        match (gk.semi_major_axis, inv_f, gk.ellipsoid) {
            (Some(a), Some(inv_f), _) => {
                // WGS84 and GRS80 differ only past the ninth digit of 1/f.
                if (a - 6_378_137.0).abs() < 0.5 && (inv_f - 298.257_22).abs() < 1e-3 {
                    Ok(Ellipsoid::new(a, inv_f))
                } else if sphere_ok && inv_f == 0.0 && (6.35e6..6.40e6).contains(&a) {
                    // Equal-area world grids (MODIS sinusoidal, EASE-Grid) are defined
                    // on a sphere whose latitude and longitude are taken as WGS84's.
                    Ok(Ellipsoid::sphere(a))
                } else {
                    Err(ELLIPSOID)
                }
            }
            (Some(_), None, _) | (None, Some(_), _) => Err("ellipsoid is incompletely specified"),
            (None, None, Some(7030) | None) => Ok(Ellipsoid::WGS84),
            (None, None, Some(7019)) => Ok(Ellipsoid::GRS80),
            (None, None, Some(_)) => Err(ELLIPSOID),
        }
    }

    /// Map a Web Mercator (`EPSG:3857`) point `(mx, my)` in metres into this CRS's `(x, y)`
    /// (in CRS linear units, or degrees for geographic / rotated-pole CRSes).
    ///
    /// Out-of-domain or non-finite inputs produce `(f64::NAN, f64::NAN)` (or non-finite values);
    /// use [`Self::transform_point`] for a checked `Option<(f64, f64)>` interface.
    #[inline(always)]
    pub fn from_3857(&self, mx: f64, my: f64) -> (f64, f64) {
        match self {
            Self::Epsg3857 => (mx, my),
            Self::WorldMercator => {
                let (lon, lat) = mercator_to_lonlat_deg(mx, my);
                world_mercator_forward(lon, lat)
            }
            Self::Geographic => mercator_to_lonlat_deg(mx, my),
            Self::TransverseMercator(tm) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                tm.forward(lon, lat)
            }
            Self::Albers(alb) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                alb.forward(lon, lat)
            }
            Self::LambertConformalConic(lcc) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                lcc.forward(lon, lat)
            }
            Self::PolarStereographic(ps) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                ps.forward(lon, lat)
            }
            Self::Laea(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::Sinusoidal(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::CylindricalEqualArea(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::EqualEarth(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::Mollweide(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::Equirectangular(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::Mercator(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::ObliqueStereographic(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::SwissObliqueMercator(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::Geostationary(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::HotineObliqueMercator(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::RotatedPole(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::Krovak(p) => {
                let (lon, lat) = mercator_to_lonlat_rad(mx, my);
                p.forward(lon, lat)
            }
            Self::DatumShifted { inner, helmert } => {
                let (lon, lat) = mercator_to_lonlat_deg(mx, my);
                let (dlon, dlat) = helmert.wgs84_to_datum_deg(lon, lat);
                inner.from_lonlat_deg(dlon, dlat)
            }
        }
    }

    /// Estimate the target pixel resolution `(rx, ry)` in source CRS units at the center of an XYZ tile,
    /// used to select the optimal COG overview IFD. Falls back to interior quadrant probes if the
    /// tile center falls outside the projection domain (e.g. UTM at low zoom).
    pub fn target_resolution_for_tile(&self, tile: TileCoord, tile_size: u32) -> (f64, f64) {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let dx = (max_x - min_x) / (tile_size as f64);
        let dy = (max_y - min_y) / (tile_size as f64);

        let probe = |fx: f64, fy: f64| -> (f64, f64) {
            let cx = min_x + fx * (max_x - min_x);
            let cy = min_y + fy * (max_y - min_y);
            let (x0, y0) = self.from_3857(cx, cy);
            let (xx, yx) = self.from_3857(cx + dx, cy);
            let (xy, yy) = self.from_3857(cx, cy - dy);
            let rx = ((xx - x0).powi(2) + (yx - y0).powi(2)).sqrt();
            let ry = ((xy - x0).powi(2) + (yy - y0).powi(2)).sqrt();
            (rx, ry)
        };

        let (rx, ry) = probe(0.5, 0.5);
        if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
            return (rx, ry);
        }
        for &(fx, fy) in &[(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
            let (rx, ry) = probe(fx, fy);
            if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
                return (rx, ry);
            }
        }
        (rx, ry)
    }

    /// Map a WGS84 `(lon_deg, lat_deg)` point in **degrees** directly into this CRS's `(x, y)`
    /// (in CRS linear units, or degrees for geographic / rotated-pole CRSes).
    ///
    /// For [`Self::Epsg3857`], this fast-path helper clamps latitudes to `±WEB_MERCATOR_MAX_LAT`
    /// (~`±85.051129°`) via [`crate::mercator::lonlat_deg_to_mercator`] for tile-matrix
    /// operations. Out-of-domain or non-finite inputs on other projections produce
    /// `(f64::NAN, f64::NAN)` (or non-finite values); use [`Self::transform_point`] for a checked
    /// `Option<(f64, f64)>` interface with unclamped Web Mercator projection over `(-90°, +90°)`.
    #[inline(always)]
    pub fn from_lonlat_deg(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        match self {
            Self::Epsg3857 => lonlat_deg_to_mercator(lon_deg, lat_deg),
            Self::WorldMercator => world_mercator_forward(lon_deg, lat_deg),
            Self::Geographic => (lon_deg, lat_deg),
            Self::TransverseMercator(tm) => tm.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Albers(alb) => alb.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::LambertConformalConic(lcc) => {
                lcc.forward(lon_deg.to_radians(), lat_deg.to_radians())
            }
            Self::PolarStereographic(ps) => ps.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Laea(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Sinusoidal(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::CylindricalEqualArea(p) => {
                p.forward(lon_deg.to_radians(), lat_deg.to_radians())
            }
            Self::EqualEarth(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Mollweide(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Equirectangular(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Mercator(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::ObliqueStereographic(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::SwissObliqueMercator(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Geostationary(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::HotineObliqueMercator(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::RotatedPole(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::Krovak(p) => p.forward(lon_deg.to_radians(), lat_deg.to_radians()),
            Self::DatumShifted { inner, helmert } => {
                let (dlon, dlat) = helmert.wgs84_to_datum_deg(lon_deg, lat_deg);
                inner.from_lonlat_deg(dlon, dlat)
            }
        }
    }

    /// Estimate metres per pixel as the shorter WGS84 geodesic from a sample to its
    /// one-pixel neighbours along each grid axis. All three input points are in this CRS.
    /// Returns zero if any projected longitude or latitude is non-finite.
    pub fn ground_resolution_m(
        &self,
        (sx0, sy0): (f64, f64),
        (sxx, syx): (f64, f64),
        (sxy, syy): (f64, f64),
    ) -> f64 {
        let (lo0, la0) = self.to_lonlat_deg(sx0, sy0);
        let (lox, lax) = self.to_lonlat_deg(sxx, syx);
        let (loy, lay) = self.to_lonlat_deg(sxy, syy);
        if !(lo0.is_finite()
            && la0.is_finite()
            && lox.is_finite()
            && lax.is_finite()
            && loy.is_finite()
            && lay.is_finite())
        {
            return 0.0;
        }
        let dx_m = crate::geodesic_inverse(lo0, la0, lox, lax).distance_m;
        let dy_m = crate::geodesic_inverse(lo0, la0, loy, lay).distance_m;
        dx_m.min(dy_m).max(0.0)
    }

    /// Inverse map a point `(x, y)` in this CRS (linear units, or degrees for geographic /
    /// rotated-pole CRSes) back to WGS84 `(lon_deg, lat_deg)` in **degrees**, normalizing
    /// longitude into `[-180, 180]`.
    ///
    /// Out-of-domain or non-finite inputs produce `(f64::NAN, f64::NAN)` (or non-finite values);
    /// use [`Self::transform_point`] for a checked `Option<(f64, f64)>` interface.
    pub fn to_lonlat_deg(&self, x: f64, y: f64) -> (f64, f64) {
        let (lon, lat) = match self {
            Self::Epsg3857 => mercator_to_lonlat_deg(x, y),
            Self::WorldMercator => world_mercator_inverse(x, y),
            Self::Geographic => (x, y),
            Self::TransverseMercator(tm) => {
                let (lon, lat) = tm.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Albers(alb) => {
                let (lon, lat) = alb.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::LambertConformalConic(lcc) => {
                let (lon, lat) = lcc.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::PolarStereographic(ps) => {
                let (lon, lat) = ps.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Laea(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Sinusoidal(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::CylindricalEqualArea(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::EqualEarth(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Mollweide(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Equirectangular(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Mercator(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::ObliqueStereographic(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::SwissObliqueMercator(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Geostationary(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::HotineObliqueMercator(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::RotatedPole(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::Krovak(p) => {
                let (lon, lat) = p.inverse(x, y);
                (lon.to_degrees(), lat.to_degrees())
            }
            Self::DatumShifted { inner, helmert } => {
                let (dlon, dlat) = inner.to_lonlat_deg(x, y);
                helmert.datum_to_wgs84_deg(dlon, dlat)
            }
        };
        let norm_lon = if lon.is_finite() && !(-180.0..=180.0).contains(&lon) {
            ((lon + 180.0).rem_euclid(360.0)) - 180.0
        } else {
            lon
        };
        (norm_lon, lat)
    }

    /// Checked forward projection from WGS84 `(lon_deg, lat_deg)` into this CRS.
    ///
    /// Unlike [`Self::from_lonlat_deg`], `Self::Epsg3857` evaluates the spherical Web Mercator
    /// formula on the open latitude domain `(-90°, +90°)` via [`lonlat_deg_to_mercator_checked`],
    /// rejecting pole singularities (`|lat| >= 90°`) instead of clamping to
    /// `±WEB_MERCATOR_MAX_LAT`.
    #[inline]
    fn project_lonlat_deg_checked(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
            return None;
        }
        let (x, y) = match self {
            Self::Epsg3857 => return lonlat_deg_to_mercator_checked(lon_deg, lat_deg),
            Self::DatumShifted { inner, helmert } => {
                let (dlon, dlat) = helmert.wgs84_to_datum_deg(lon_deg, lat_deg);
                return inner.project_lonlat_deg_checked(dlon, dlat);
            }
            Self::WorldMercator => Mercator::new_1sp(Ellipsoid::WGS84, 0.0, 1.0, 0.0, 0.0)
                .forward(lon_deg.to_radians(), lat_deg.to_radians()),
            other => other.from_lonlat_deg(lon_deg, lat_deg),
        };
        (x.is_finite() && y.is_finite()).then_some((x, y))
    }

    /// Transform a single point `(x, y)` from `self` into `dst` (in each CRS's native units:
    /// degrees for geographic / rotated-pole CRSes, CRS linear units for projected CRSes).
    ///
    /// # Domain & Validation
    ///
    /// - Returns `None` if either input coordinate is non-finite.
    /// - When `self` is a geographic CRS (including datum-shifted geographic CRSes), latitude
    ///   (`y`) must lie in `[-90°, +90°]`. This check runs **before** the identical-CRS fast path
    ///   and before projecting, so out-of-range latitudes such as `95°` return `None` even for
    ///   `EPSG:4326 -> EPSG:4326`.
    /// - Intermediate WGS84 geographic coordinates must also be finite with latitude in
    ///   `[-90°, +90°]`.
    /// - When `dst` is Web Mercator (`EPSG:3857`), valid latitudes on the open interval
    ///   `(-90°, +90°)` are projected with the spherical Web Mercator formula
    ///   `y = R * ln(tan(pi/4 + lat_rad/2))` without clamping to the `±85.051129°`
    ///   `WebMercatorQuad` tile cap. Pole singularities (`|lat| >= 90°`) return `None`.
    ///   For explicit tile-matrix clamping to `±WEB_MERCATOR_MAX_LAT`, use
    ///   [`crate::mercator::lonlat_deg_to_mercator`].
    /// - Returns `None` if the projected output is non-finite or falls outside either
    ///   projection's valid domain.
    #[inline]
    pub fn transform_point(&self, dst: &CrsModel, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if self.is_geographic() && !(-90.0..=90.0).contains(&y) {
            return None;
        }
        if self == dst {
            return Some((x, y));
        }
        let (lon, lat) = self.to_lonlat_deg(x, y);
        if !lon.is_finite() || !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
            return None;
        }
        dst.project_lonlat_deg_checked(lon, lat)
    }

    /// Transform an axis-aligned bounding box `[min_x, min_y, max_x, max_y]` from `self` into
    /// `dst` by sampling all four edges, projection footprint boundaries, and enclosed poles.
    ///
    /// Fast-paths identical CRSes (`self == dst`). Falls back to a 3×3 interior sample grid
    /// when boundary sampling yields no points. Returns `None` if any input coordinate is
    /// non-finite or no sampled point transforms to finite coordinates.
    ///
    /// For Web Mercator at an enclosed pole, the mathematical extent is unbounded. The finite
    /// estimate includes sampled northings and reaches at least the corresponding tile-matrix edge.
    pub fn transform_bbox(&self, dst: &CrsModel, bbox: [f64; 4]) -> Option<[f64; 4]> {
        let [raw_x0, raw_y0, raw_x1, raw_y1] = bbox;
        if !raw_x0.is_finite() || !raw_y0.is_finite() || !raw_x1.is_finite() || !raw_y1.is_finite()
        {
            return None;
        }
        let (x0, x1) = if raw_x0 <= raw_x1 {
            (raw_x0, raw_x1)
        } else {
            (raw_x1, raw_x0)
        };
        let (y0, y1) = if raw_y0 <= raw_y1 {
            (raw_y0, raw_y1)
        } else {
            (raw_y1, raw_y0)
        };
        if self.is_geographic() && (y1 < -90.0 || y0 > 90.0) {
            return None;
        }
        if self == dst {
            return Some([x0, y0, x1, y1]);
        }

        let steps = if matches!(self.unshifted(), Self::Geostationary(_)) {
            32
        } else {
            16
        };
        let jump_threshold = if dst.is_geographic() {
            180.0
        } else if dst.is_web_mercator() {
            ORIGIN_SHIFT
        } else {
            f64::INFINITY
        };

        let w = x1 - x0;
        let h = y1 - y0;
        let mut acc = walk_edge_bounds(w, h, steps, jump_threshold, |dx, dy| {
            self.transform_point(dst, x0 + dx, y0 + dy)
        });

        // Intersect the box edges and the two symmetry axes with the source footprint.
        // A full disk can have no valid edge samples; a narrow strip can miss every knot.
        let bounds = [x0, y0, x1, y1];
        let project = |x, y| self.transform_point(dst, x, y);
        match self.unshifted() {
            Self::Geostationary(g) => sample_lobe_sections(
                &mut acc, bounds, (g.false_easting, g.false_northing),
                |dy| g.limb_half_span(dy, g.ab2, 1.0),
                |dx| g.limb_half_span(dx, 1.0, g.ab2),
                project,
            ),
            Self::Sinusoidal(s) => {
                let r = s.a * std::f64::consts::PI / s.unit;
                sample_lobe_sections(
                    &mut acc, bounds, (s.false_easting, s.false_northing),
                    |dy| {
                        let (_, lat) = s.inverse(s.false_easting, s.false_northing + dy);
                        r * lat.cos() / (1.0 - s.e2 * lat.sin().powi(2)).sqrt()
                    },
                    |dx| {
                        // Solve x²/r² = cos²(phi)/(1-e² sin²(phi)) on the cut.
                        let q = (dx / r).powi(2);
                        let lat = ((1.0 - q) / (1.0 - s.e2 * q)).sqrt().asin();
                        s.forward(s.lon0, lat).1 - s.false_northing
                    },
                    project,
                );
            }
            Self::Mollweide(m) => {
                let ry = m.a * std::f64::consts::SQRT_2 / m.unit;
                let rx = 2.0 * ry;
                sample_lobe_sections(
                    &mut acc, bounds, (m.false_easting, m.false_northing),
                    |dy| rx * (1.0 - (dy / ry).powi(2)).sqrt(),
                    |dx| ry * (1.0 - (dx / rx).powi(2)).sqrt(),
                    project,
                );
            }
            _ => {}
        }

        // Polar parallels are circular arcs with extrema a quarter turn apart.
        if self.is_geographic() && let Self::PolarStereographic(ps) = dst.unshifted() {
            for quadrant in 0..4 {
                let lon = ps.lon0.to_degrees() + f64::from(quadrant) * 90.0;
                if (lon - x0).rem_euclid(360.0) <= w {
                    acc.push_point(project(lon, y0));
                    acc.push_point(project(lon, y1));
                }
            }
        }

        if self.is_geographic()
            && let Self::Mollweide(m) = dst.unshifted()
        {
            let lat = 0.0_f64.clamp(y0, y1);
            acc.push_point(self.transform_point(dst, x0, lat));
            acc.push_point(self.transform_point(dst, x1, lat));
            // First copy of the cut at or east of the west edge. At the cut the
            // two limiting eastings are symmetric about false easting.
            let cut = x0 + (m.lon0.to_degrees() + 180.0 - x0).rem_euclid(360.0);
            if cut <= x1 {
                let (x, y) = m.forward(m.lon0 + std::f64::consts::PI, lat.to_radians());
                let radius = (x - m.false_easting).abs();
                if cut < x1 {
                    acc.push_point(Some((m.false_easting - radius, y)));
                }
                if cut > x0 || cut + 360.0 <= x1 {
                    acc.push_point(Some((m.false_easting + radius, y)));
                }
            }
        }

        if matches!(dst.unshifted(), Self::RotatedPole(_)) {
            for lat in [-90.0, 90.0] {
                if let Some((x, y)) = dst.transform_point(self, 0.0, lat)
                    && (y0..=y1).contains(&y)
                    && ((x0..=x1).contains(&x)
                        || (self.is_geographic() && (x - x0).rem_euclid(360.0) <= w))
                {
                    acc.push_point(Some((-180.0, lat)));
                    acc.push_point(Some((180.0, lat)));
                }
            }
        }

        if acc.crosses_seam {
            if dst.is_geographic() {
                acc.min_x = -180.0;
                acc.max_x = 180.0;
            } else if dst.is_web_mercator() {
                acc.min_x = -ORIGIN_SHIFT;
                acc.max_x = ORIGIN_SHIFT;
            }
        }

        // Check whether North or South Pole lies inside the source bbox.
        let skip_poles = matches!(
            self.unshifted(),
            Self::Epsg3857 | Self::Geographic | Self::WorldMercator | Self::Mercator(_)
        );
        if !skip_poles {
            let is_line_pole = matches!(
                self.unshifted(),
                Self::CylindricalEqualArea(_) | Self::EqualEarth(_) | Self::Equirectangular(_)
            );
            for pole_lat in [90.0_f64, -90.0_f64] {
                let (px, py) = self.from_lonlat_deg(0.0, pole_lat);
                if px.is_finite()
                    && py.is_finite()
                    && px >= x0
                    && px <= x1
                    && py >= y0
                    && py <= y1
                {
                    if dst.is_geographic() {
                        if !is_line_pole {
                            acc.min_x = -180.0;
                            acc.max_x = 180.0;
                        }
                        if pole_lat > 0.0 {
                            acc.max_y = 90.0;
                        } else {
                            acc.min_y = -90.0;
                        }
                    } else if dst.is_web_mercator() {
                        acc.min_x = -ORIGIN_SHIFT;
                        acc.max_x = ORIGIN_SHIFT;
                        if pole_lat > 0.0 {
                            acc.max_y = acc.max_y.max(ORIGIN_SHIFT);
                        } else {
                            acc.min_y = acc.min_y.min(-ORIGIN_SHIFT);
                        }
                    } else {
                        let (dx, dy) = dst.from_lonlat_deg(0.0, pole_lat);
                        acc.push_point((dx.is_finite() && dy.is_finite()).then_some((dx, dy)));
                    }
                }
            }
        }

        // A geographic bbox touching a pole (`±90°`) has pole-edge samples rejected by
        // `transform_point` when targeting Web Mercator; ensure the vertical extent still
        // reaches at least the WebMercatorQuad tile edge (`±ORIGIN_SHIFT`).
        if self.is_geographic() && dst.is_web_mercator() && acc.is_valid() {
            if y1 == 90.0 {
                acc.max_y = acc.max_y.max(ORIGIN_SHIFT);
            }
            if y0 == -90.0 {
                acc.min_y = acc.min_y.min(-ORIGIN_SHIFT);
            }
        }

        // Interior 3×3 fallback for lobe-bounded projections whose edges fall outside domain.
        if !acc.is_valid() {
            for iy in 1..=3 {
                for ix in 1..=3 {
                    let sx = x0 + w * (ix as f64 / 4.0);
                    let sy = y0 + h * (iy as f64 / 4.0);
                    acc.push_point(self.transform_point(dst, sx, sy));
                }
            }
        }

        acc.is_valid().then(|| acc.bounds())
    }

    /// Compute the WGS84 (`EPSG:4326`) bounding box `[min_lon, min_lat, max_lon, max_lat]` in
    /// degrees for an extent `[min_x, min_y, max_x, max_y]` in this CRS.
    ///
    /// Convenience wrapper around [`Self::transform_bbox`] targeting [`CrsModel::Geographic`],
    /// avoiding the need to construct a synthetic pixel grid and [`Affine2D`] when only an extent
    /// is available.
    #[inline]
    pub fn wgs84_bounds_of_bbox(&self, bbox: [f64; 4]) -> Option<[f64; 4]> {
        self.transform_bbox(&Self::Geographic, bbox)
    }

    /// Transform a typed [`Bounds`] from `self` into `dst` (see [`Self::transform_bbox`]).
    #[inline]
    pub fn transform_bounds(&self, dst: &CrsModel, bounds: Bounds) -> Option<Bounds> {
        self.transform_bbox(dst, bounds.to_array())
            .map(Bounds::from_array)
    }

    /// Compute the WGS84 (`EPSG:4326`) [`Bounds`] in degrees for `bounds` in this CRS
    /// (see [`Self::wgs84_bounds_of_bbox`]).
    #[inline]
    pub fn wgs84_bounds_of(&self, bounds: Bounds) -> Option<Bounds> {
        self.wgs84_bounds_of_bbox(bounds.to_array())
            .map(Bounds::from_array)
    }

    /// Canonical longitude domain (`0..360` wrap, `[-360..0]` wrap, and `#862` global half-cell
    /// antimeridian clamp) derived from a `pixel_to_crs` affine transform and raster `width`.
    ///
    /// Returns [`LonDomain::NONE`] for non-geographic, non-rotated-pole CRS models.
    #[inline]
    pub fn lon_domain(&self, pixel_to_crs: &Affine2D, width: u32) -> LonDomain {
        if !self.is_geographic() && !matches!(self.unshifted(), Self::RotatedPole(_)) {
            return LonDomain::NONE;
        }
        let (x0, _) = pixel_to_crs.forward(0.0, 0.0);
        let (x1, _) = pixel_to_crs.forward(width as f64, 0.0);
        LonDomain::from_bounds(x0.min(x1), x0.max(x1), width)
    }

    /// Canonical longitude domain derived from a `crs_to_pixel` affine transform and raster `width`.
    ///
    /// Equivalent to [`Self::lon_domain`] on `crs_to_pixel.invert()`, with a direct zero-inversion
    /// fast path for axis-aligned transforms.
    #[inline]
    pub fn lon_domain_from_crs_to_pixel(&self, crs_to_pixel: &Affine2D, width: u32) -> LonDomain {
        if !self.is_geographic() && !matches!(self.unshifted(), Self::RotatedPole(_)) {
            return LonDomain::NONE;
        }
        if crs_to_pixel.is_axis_aligned() {
            if crs_to_pixel.a.abs() <= 1e-18 {
                return LonDomain::NONE;
            }
            let x0 = -crs_to_pixel.c / crs_to_pixel.a;
            let x1 = (width as f64 - crs_to_pixel.c) / crs_to_pixel.a;
            LonDomain::from_bounds(x0.min(x1), x0.max(x1), width)
        } else if let Some(pixel_to_crs) = crs_to_pixel.invert() {
            self.lon_domain(&pixel_to_crs, width)
        } else {
            LonDomain::NONE
        }
    }

    /// Returns `Some(min_lon)` when this is a Geographic CRS whose raster extent uses `0..360`
    /// longitudes (including pixel-centered NOAA GFS / ECMWF ERA5 grids with `-dx/2` western
    /// overhang), so longitudes `< min_lon` should be wrapped by `+360.0` while longitudes in
    /// `[min_lon, 0.0)` remain directly in column 0.
    #[inline]
    pub fn geographic_0_360_min_lon(&self, pixel_to_crs: &Affine2D, width: u32) -> Option<f64> {
        self.lon_domain(pixel_to_crs, width).wrap_lo
    }

    /// Returns `Some(max_lon)` when this is a Geographic CRS whose raster extent uses negative
    /// west-antimeridian longitudes (e.g. `[-190, -170]`), so longitudes `> max_lon` (e.g. `+175°E`)
    /// should be wrapped by `-360.0` into the raster's domain.
    #[inline]
    pub fn geographic_neg_180_max_lon(&self, pixel_to_crs: &Affine2D, width: u32) -> Option<f64> {
        self.lon_domain(pixel_to_crs, width).wrap_hi
    }

    /// Returns `true` when this is a Geographic CRS whose raster extent uses `0..360` longitudes
    /// (including pixel-centered NOAA GFS / ECMWF ERA5 grids with `-dx/2` western overhang).
    #[inline]
    pub fn is_geographic_0_360(&self, pixel_to_crs: &Affine2D, width: u32) -> bool {
        self.geographic_0_360_min_lon(pixel_to_crs, width).is_some()
    }

    /// Exact WGS84 geographic bounding box `[min_lon, min_lat, max_lon, max_lat]`, using a
    /// nonlinear `GcpPoly` when present or delegating directly to the zero-overhead affine path
    /// when `gcp_poly` is `None`.
    pub fn wgs84_bounds(
        &self,
        pixel_to_crs: &Affine2D,
        gcp_poly: Option<&GcpPoly>,
        width: u32,
        height: u32,
    ) -> [f64; 4] {
        let Some(poly) = gcp_poly else {
            return self.wgs84_bounds_affine(pixel_to_crs, width, height);
        };
        let acc = walk_edge_bounds(width as f64, height as f64, 16, f64::INFINITY, |col, row| {
            let (sx, sy) = poly.pixel_to_crs(col, row);
            Some(self.to_lonlat_deg(sx, sy))
        });
        if !acc.is_valid() {
            return self.wgs84_bounds_affine(pixel_to_crs, width, height);
        }
        acc.bounds()
    }

    /// Affine-only fast path for [`Self::wgs84_bounds`] (edge samples + pole check).
    #[inline(always)]
    fn wgs84_bounds_affine(&self, pixel_to_crs: &Affine2D, width: u32, height: u32) -> [f64; 4] {
        let w = width as f64;
        let h = height as f64;
        if self.is_wgs84_degrees() {
            let mut acc = EdgeBoundsAcc::new(f64::INFINITY);
            for (col, row) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
                acc.push_point(Some(pixel_to_crs.forward(col, row)));
            }
            if !acc.is_valid() {
                return [-180.0, -85.05112878, 180.0, 85.05112878];
            }
            // Publish full-period grids in canonical longitude so footprint culling agrees
            // with the wrapped column lookup. Keep regional antimeridian bounds in native degrees.
            let domain = self.lon_domain(pixel_to_crs, width);
            if (domain.global.is_some() || domain.wrap_lo.is_some()) && acc.max_x - acc.min_x >= 359.0 {
                return [-180.0, acc.min_y, 180.0, acc.max_y];
            }
            return acc.bounds();
        }
        if pixel_to_crs.is_axis_aligned()
            && matches!(self.unshifted(), Self::Geostationary(_) | Self::Sinusoidal(_) | Self::Mollweide(_))
        {
            let (x0, y0) = pixel_to_crs.forward(0.0, 0.0);
            let (x1, y1) = pixel_to_crs.forward(w, h);
            return self.wgs84_bounds_of_bbox([x0, y0, x1, y1])
                .unwrap_or([-180.0, -85.05112878, 180.0, 85.05112878]);
        }
        let steps = if matches!(self.unshifted(), Self::Geostationary(_)) {
            32
        } else {
            8
        };

        let sample_pt = |col: f64, row: f64| -> Option<(f64, f64)> {
            let (sx, sy) = pixel_to_crs.forward(col, row);
            Some(self.to_lonlat_deg(sx, sy))
        };

        let mut acc = walk_edge_bounds(w, h, steps, 180.0, sample_pt);

        // Full-disk Geostationary rasters have all 4 corners in deep space and borders tangent
        // to the limb; sample along the inscribed horizon limb and sub-satellite crosshairs.
        if let Self::Geostationary(geos) = self.unshifted()
            && let Some(crs_to_pixel) = pixel_to_crs.invert()
        {
            let max_r = geos.max_limb_angle_rad() * 1.05;
            let scale = geos.h / geos.unit;
            acc.walk_polyline(
                (0..=72).filter_map(|i| {
                    let ang = (i as f64) * std::f64::consts::TAU / 72.0;
                    let (sin_a, cos_a) = ang.sin_cos();
                    let mut lo = 0.0_f64;
                    let mut hi = max_r;
                    for _ in 0..24 {
                        let mid = 0.5 * (lo + hi);
                        let sx = geos.false_easting + mid * cos_a * scale;
                        let sy = geos.false_northing + mid * sin_a * scale;
                        let (lon, _) = geos.inverse(sx, sy);
                        if lon.is_finite() {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let r = lo * (1.0 - 1e-4);
                    let sx = geos.false_easting + r * cos_a * scale;
                    let sy = geos.false_northing + r * sin_a * scale;
                    let (col, row) = crs_to_pixel.forward(sx, sy);
                    (col >= 0.0 && col <= w && row >= 0.0 && row <= h).then_some((col, row))
                }),
                sample_pt,
            );

            let r_lim = geos.max_limb_angle_rad();
            acc.walk_polyline(
                (0..=64).filter_map(|i| {
                    let t = -r_lim + (2.0 * r_lim) * (i as f64 / 64.0);
                    let (col, row) = crs_to_pixel
                        .forward(geos.false_easting + t * scale, geos.false_northing);
                    (col >= 0.0 && col <= w && row >= 0.0 && row <= h).then_some((col, row))
                }),
                sample_pt,
            );
            acc.walk_polyline(
                (0..=64).filter_map(|i| {
                    let t = -r_lim + (2.0 * r_lim) * (i as f64 / 64.0);
                    let (col, row) = crs_to_pixel
                        .forward(geos.false_easting, geos.false_northing + t * scale);
                    (col >= 0.0 && col <= w && row >= 0.0 && row <= h).then_some((col, row))
                }),
                sample_pt,
            );
        }

        if let Self::Mollweide(m) = self.unshifted()
            && let Some(crs_to_pixel) = pixel_to_crs.invert()
        {
            let corners = [
                pixel_to_crs.forward(0.0, 0.0),
                pixel_to_crs.forward(w, 0.0),
                pixel_to_crs.forward(0.0, h),
                pixel_to_crs.forward(w, h),
            ];
            let bx0 = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
            let bx1 = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
            let by0 = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
            let by1 = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
            let x_c = m.false_easting;
            let y_c = m.false_northing;
            let y_half = m.a * std::f64::consts::SQRT_2 / m.unit;
            let x_eq_max = 2.0 * y_half;
            let cy0 = by0.max(y_c - y_half);
            let cy1 = by1.min(y_c + y_half);
            let mut push_crs_if_in_raster = |sx: f64, sy: f64| {
                let (col, row) = crs_to_pixel.forward(sx, sy);
                if col >= -1e-6 && col <= w + 1e-6 && row >= -1e-6 && row <= h + 1e-6 {
                    let (lon, lat) = self.to_lonlat_deg(sx, sy);
                    if lon.is_finite() && lat.is_finite() {
                        acc.push_point(Some((lon, lat)));
                    }
                }
            };
            if cy0 <= cy1 {
                for y in [cy0, cy1, y_c] {
                    if y < cy0 || y > cy1 {
                        continue;
                    }
                    let sin_t = ((y - y_c) / y_half).clamp(-1.0, 1.0);
                    let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
                    let x_half = x_eq_max * cos_t;
                    let lx = bx0.max(x_c - x_half);
                    let rx = bx1.min(x_c + x_half);
                    if lx <= rx {
                        push_crs_if_in_raster(lx, y);
                        push_crs_if_in_raster(rx, y);
                        if lx <= x_c && x_c <= rx {
                            push_crs_if_in_raster(x_c, y);
                        }
                    }
                }
                for x_edge in [bx0, bx1] {
                    let dx = (x_edge - x_c).abs();
                    if dx <= x_eq_max {
                        let cos_t = (dx / x_eq_max).clamp(0.0, 1.0);
                        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                        for y_int in [y_c - y_half * sin_t, y_c + y_half * sin_t] {
                            if y_int >= by0 && y_int <= by1 {
                                push_crs_if_in_raster(x_edge, y_int);
                            }
                        }
                    }
                }
            }
        }

        if acc.crosses_seam {
            acc.min_x = -180.0;
            acc.max_x = 180.0;
        }

        // Check whether North or South Pole lies inside the raster footprint.
        // For polar/azimuthal projections, enclosing a pole means the raster spans all longitudes
        // [-180, 180]; for cylindrical/pseudocylindrical projections (CEA, EqualEarth), poles are
        // horizontal lines, so only extend min_lat / max_lat without expanding longitude.
        let (north_pole, south_pole) = self.poles_inside_raster(pixel_to_crs, w, h, true);
        if north_pole || south_pole {
            let is_line_pole = matches!(
                self.unshifted(),
                Self::CylindricalEqualArea(_) | Self::EqualEarth(_) | Self::Equirectangular(_)
            );
            if !is_line_pole {
                acc.min_x = -180.0;
                acc.max_x = 180.0;
            }
            if north_pole {
                acc.max_y = 90.0;
            }
            if south_pole {
                acc.min_y = -90.0;
            }
        }

        // Fallback if all border samples fell outside a lobe-bounded projection (e.g. Sinusoidal)
        if !acc.is_valid() {
            for iy in 1..=3 {
                for ix in 1..=3 {
                    acc.push_point(sample_pt(w * ix as f64 / 4.0, h * iy as f64 / 4.0));
                }
            }
        }
        if !acc.is_valid() {
            return [-180.0, -85.05112878, 180.0, 85.05112878];
        }
        if self.is_geographic() && self.is_geographic_0_360(pixel_to_crs, width) {
            if acc.max_x - acc.min_x >= 359.0 {
                return [-180.0, acc.min_y, 180.0, acc.max_y];
            } else if acc.min_x >= 180.0 {
                return [acc.min_x - 360.0, acc.min_y, acc.max_x - 360.0, acc.max_y];
            } else if acc.max_x > 180.0 {
                return [acc.min_x, acc.min_y, acc.max_x - 360.0, acc.max_y];
            }
        }

        acc.bounds()
    }

    /// Check whether the North and/or South Pole lies inside the `[0..w] × [0..h]` raster.
    fn poles_inside_raster(
        &self,
        pixel_to_crs: &Affine2D,
        w: f64,
        h: f64,
        include_line_poles: bool,
    ) -> (bool, bool) {
        let skip = matches!(
            self.unshifted(),
            Self::Epsg3857 | Self::Geographic | Self::WorldMercator | Self::Mercator(_)
        ) || (!include_line_poles
            && matches!(
                self.unshifted(),
                Self::CylindricalEqualArea(_) | Self::EqualEarth(_) | Self::Equirectangular(_)
            ));
        if skip {
            return (false, false);
        }
        let Some(crs_to_pixel) = pixel_to_crs.invert() else {
            return (false, false);
        };
        let contains_pole = |pole_lat: f64| -> bool {
            let (px_crs, py_crs) = self.from_lonlat_deg(0.0, pole_lat);
            if px_crs.is_finite() && py_crs.is_finite() {
                let (col, row) = crs_to_pixel.forward(px_crs, py_crs);
                col >= 0.0 && col <= w && row >= 0.0 && row <= h
            } else {
                false
            }
        };
        (contains_pole(90.0), contains_pole(-90.0))
    }

    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WebMercatorQuad` for a raster,
    /// matching `rio-tiler`'s `SpatialMixin` (`GDALSuggestedWarpOutput2` diagonal resolution,
    /// `get_maximum_overview_level(..., minsize=256)`, and `morecantile.zoom_for_res("auto")`).
    pub fn web_mercator_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        _overview_factor: f64,
    ) -> (u8, u8) {
        self.tms_zoom_range(pixel_to_crs, width, height, ZoomTms::WebMercator)
    }

    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` for OGC `WorldCRS84Quad`
    /// (`cellSize(z=0) = 180° / 256 = 0.703125°`, `maxzoom = 23`), matching `rio-tiler`
    /// and `morecantile.zoom_for_res("auto")` while guarding polar `1/cos(lat)` singularities.
    pub fn world_crs84_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        _overview_factor: f64,
    ) -> (u8, u8) {
        self.tms_zoom_range(pixel_to_crs, width, height, ZoomTms::WorldCrs84)
    }

    fn tms_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        tms: ZoomTms,
    ) -> (u8, u8) {
        let wf = (width.max(1)) as f64;
        let hf = (height.max(1)) as f64;
        let (cell0, max_z, half_world, native_min_res, warped_min_res, is_native) = match tms {
            ZoomTms::WebMercator => (
                CELL0_MERC,
                MAX_Z_MERC,
                ORIGIN_SHIFT,
                1e-6,
                1e-3,
                matches!(self, Self::Epsg3857),
            ),
            ZoomTms::WorldCrs84 => (
                CELL0_CRS84,
                MAX_Z_CRS84,
                180.0,
                1e-8,
                1e-8,
                self.is_wgs84_degrees(),
            ),
        };

        let (res, warp_w, warp_h) = if is_native {
            let dx = pixel_to_crs.a.hypot(pixel_to_crs.d);
            let dy = pixel_to_crs.b.hypot(pixel_to_crs.e);
            (dx.max(dy).max(native_min_res), wf, hf)
        } else {
            let project = |col: f64, row: f64| -> Option<(f64, f64)> {
                let (sx, sy) = pixel_to_crs.forward(col, row);
                let (lon, lat) = self.to_lonlat_deg(sx, sy);
                if !lon.is_finite() || !lat.is_finite() {
                    return None;
                }
                let (tx, ty) = match tms {
                    ZoomTms::WebMercator => lonlat_deg_to_mercator(lon, lat),
                    ZoomTms::WorldCrs84 => (lon, lat),
                };
                (tx.is_finite() && ty.is_finite()).then_some((tx, ty))
            };

            let mut acc = walk_edge_bounds(wf, hf, 20, half_world, project);
            let ul = project(0.0, 0.0);
            let lr = project(wf, hf);

            // Near poles (>80°) in WorldCRS84, fall back to cos(lat)-scaled local Jacobian
            // to avoid the 1/cos(lat) longitude blow-up.
            let lat_ok = tms != ZoomTms::WorldCrs84
                || (acc.is_valid() && acc.min_y.abs().max(acc.max_y.abs()) < 80.0);

            if lat_ok
                && let Some(diag) =
                    warped_diagonal_res(&acc, ul, lr, wf, hf, warped_min_res)
            {
                diag
            } else {
                // For WebMercator, check if a pole lies inside the raster (e.g. Antarctic
                // EPSG:3031 or Arctic UPS) and match GDAL's warped-extent diagonal resolution.
                let mut pole_res = None;
                if tms == ZoomTms::WebMercator {
                    let (north, south) = self.poles_inside_raster(pixel_to_crs, wf, hf, false);
                    if north || south {
                        acc.min_x = -ORIGIN_SHIFT;
                        acc.max_x = ORIGIN_SHIFT;
                        if north {
                            acc.max_y = ORIGIN_SHIFT;
                        }
                        if south {
                            acc.min_y = -ORIGIN_SHIFT;
                        }
                        if acc.is_valid() {
                            let span_x = (acc.max_x - acc.min_x).max(1.0);
                            let span_y = (acc.max_y - acc.min_y).max(1.0);
                            let res = span_x.hypot(span_y) / wf.hypot(hf);
                            let ww = (span_x / res + 0.5).floor().max(1.0);
                            let wh = (span_y / res + 0.5).floor().max(1.0);
                            pole_res = Some((res, ww, wh));
                        }
                    }
                }

                if let Some(pr) = pole_res {
                    pr
                } else {
                    // Safe fallback for antimeridian-crossing / polar CRS84 / partially
                    // out-of-domain rasters: local 1-pixel Jacobian at the raster center.
                    let cx = wf * 0.5;
                    let cy = hf * 0.5;
                    let step_px = (wf.min(hf) * 0.01).clamp(1.0, 64.0);
                    let px_res = if let (Some((x0, y0)), Some((xx, yx)), Some((xy, yy))) = (
                        project(cx, cy),
                        project(cx + step_px, cy),
                        project(cx, cy + step_px),
                    ) {
                        let wrap_dx = |d: f64| -> f64 {
                            if d > half_world {
                                d - 2.0 * half_world
                            } else if d < -half_world {
                                d + 2.0 * half_world
                            } else {
                                d
                            }
                        };
                        let x_scale = match tms {
                            ZoomTms::WebMercator => 1.0,
                            ZoomTms::WorldCrs84 => y0.to_radians().cos().abs(),
                        };
                        let dx = (wrap_dx(xx - x0) * x_scale).hypot(yx - y0) / step_px;
                        let dy = (wrap_dx(xy - x0) * x_scale).hypot(yy - y0) / step_px;
                        let local = dx.max(dy);
                        if local.is_finite() && local > warped_min_res {
                            local
                        } else {
                            self.bounds_fallback_res(BoundsFallbackParams {
                                pixel_to_crs,
                                width,
                                height,
                                wf,
                                hf,
                                tms,
                                x_scale,
                            })
                        }
                    } else {
                        self.bounds_fallback_res(BoundsFallbackParams {
                            pixel_to_crs,
                            width,
                            height,
                            wf,
                            hf,
                            tms,
                            x_scale: 1.0,
                        })
                    };
                    (px_res, wf, hf)
                }
            }
        };

        zoom_range_from_res(res, warp_w, warp_h, cell0, max_z)
    }

    fn bounds_fallback_res(&self, p: BoundsFallbackParams<'_>) -> f64 {
        let [w, s, e, n] = self.wgs84_bounds_affine(p.pixel_to_crs, p.width, p.height);
        let (span_x, span_y, floor) = match p.tms {
            ZoomTms::WebMercator => {
                let (a0, b0) = lonlat_deg_to_mercator(w, s);
                let (a1, b1) = lonlat_deg_to_mercator(e, n);
                ((a1 - a0).abs(), (b1 - b0).abs(), 1.0)
            }
            ZoomTms::WorldCrs84 => ((e - w).abs() * p.x_scale, (n - s).abs(), 1e-6),
        };
        span_x.max(span_y).max(floor) / p.wf.max(p.hf)
    }
}

#[derive(Debug, Clone, Copy)]
struct BoundsFallbackParams<'a> {
    pixel_to_crs: &'a Affine2D,
    width: u32,
    height: u32,
    wf: f64,
    hf: f64,
    tms: ZoomTms,
    x_scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZoomTms {
    WebMercator,
    WorldCrs84,
}

/// Construct a projected [`CrsModel`] from a canonical [`crate::epsg_extended::ExtMethod`] tag,
/// ellipsoid, linear unit (`metres per CRS unit`), and 7-slot parameter vector whose false
/// easting/northing offsets are already expressed in CRS units.
pub(crate) fn build_projected_model_in_crs_units(
    method: crate::epsg_extended::ExtMethod,
    ellip: Ellipsoid,
    unit: f64,
    p: &[f64; 7],
) -> CrsModel {
    use crate::epsg_extended::ExtMethod as M;
    use crate::projection_spec::{ProjectionMethod as PM, ProjectionSpec};

    let (pm, false_easting, false_northing) = match method {
        M::Tm => (
            PM::TransverseMercator {
                lat0_deg: p[0],
                lon0_deg: p[1],
                k0: p[2],
            },
            p[3],
            p[4],
        ),
        M::Lcc2sp => (
            PM::Lcc2sp {
                lat1_deg: p[0],
                lat2_deg: p[1],
                lat0_deg: p[2],
                lon0_deg: p[3],
            },
            p[4],
            p[5],
        ),
        M::Lcc1sp => (
            PM::Lcc1sp {
                lat0_deg: p[0],
                lon0_deg: p[1],
                k0: p[2],
            },
            p[3],
            p[4],
        ),
        M::Albers => (
            PM::Albers {
                lat1_deg: p[0],
                lat2_deg: p[1],
                lat0_deg: p[2],
                lon0_deg: p[3],
            },
            p[4],
            p[5],
        ),
        M::PolarTs => (
            PM::PolarStandardParallel {
                lat_ts_deg: p[0],
                lon0_deg: p[1],
            },
            p[2],
            p[3],
        ),
        M::PolarK => (
            PM::PolarPoleScale {
                south: p[0] < 0.0,
                k0: p[1],
                lon0_deg: p[2],
            },
            p[3],
            p[4],
        ),
        M::Laea => (
            PM::LambertAzimuthalEqualArea {
                lat0_deg: p[0],
                lon0_deg: p[1],
            },
            p[2],
            p[3],
        ),
        M::Sinusoidal => (PM::Sinusoidal { lon0_deg: p[0] }, p[1], p[2]),
        M::Cea => (
            PM::CylindricalEqualArea {
                lat_ts_deg: p[0],
                lon0_deg: p[1],
            },
            p[2],
            p[3],
        ),
        M::EqualEarth => (PM::EqualEarth { lon0_deg: p[0] }, p[1], p[2]),
        M::OmercA | M::OmercB => (
            PM::HotineObliqueMercator {
                lat0_deg: p[0],
                lonc_deg: p[1],
                alpha_deg: p[2],
                gamma_deg: p[3],
                k0: p[4],
                no_uoff: matches!(method, M::OmercA),
            },
            p[5],
            p[6],
        ),
        M::Merc1sp => (
            PM::Mercator1sp {
                lon0_deg: p[0],
                k0: p[1],
            },
            p[2],
            p[3],
        ),
        M::Merc2sp => (
            PM::Mercator2sp {
                lat_ts_deg: p[0],
                lon0_deg: p[1],
            },
            p[2],
            p[3],
        ),
        M::Eqc => (
            PM::Equirectangular {
                lat_ts_deg: p[0],
                lat0_deg: p[1],
                lon0_deg: p[2],
            },
            p[3],
            p[4],
        ),
        M::ObliqueStere => (
            PM::ObliqueStereographic {
                lat0_deg: p[0],
                lon0_deg: p[1],
                k0: p[2],
            },
            p[3],
            p[4],
        ),
        M::Somerc => (
            PM::SwissObliqueMercator {
                lat0_deg: p[0],
                lon0_deg: p[1],
            },
            p[2],
            p[3],
        ),
    };

    ProjectionSpec {
        method: pm,
        ellipsoid: ellip,
        metres_per_unit: unit,
        false_easting,
        false_northing,
    }
    .build_base()
}

/// Construct a [`CrsModel::Mollweide`] from metre-denominated false easting/northing offsets,
/// returning `(model, 54009)` for World Mollweide and `(model, 0)` otherwise.
pub(crate) fn build_mollweide_from_metres(
    ellip: Ellipsoid,
    lon0_deg: f64,
    fe_m: f64,
    fn_m: f64,
    unit_m: f64,
) -> (CrsModel, u16) {
    use crate::projection_spec::{ProjectionMethod, ProjectionSpec};

    let model = ProjectionSpec {
        method: ProjectionMethod::Mollweide { lon0_deg },
        ellipsoid: ellip,
        metres_per_unit: unit_m,
        false_easting: fe_m / unit_m,
        false_northing: fn_m / unit_m,
    }
    .build_base();
    let is_world_mollweide = (ellip.a - Ellipsoid::WGS84.a).abs() <= 1.0
        && lon0_deg.abs() <= 1e-9
        && fe_m.abs() <= 1e-6
        && fn_m.abs() <= 1e-6
        && (unit_m - 1.0).abs() <= 1e-9;
    let code = if is_world_mollweide { 54009 } else { 0 };
    (model, code)
}

/// Construct a [`CrsModel::Geostationary`] from metre-denominated height and false
/// easting/northing offsets.
pub(crate) fn build_geostationary_from_metres(
    ellip: Ellipsoid,
    h_m: f64,
    lon0_deg: f64,
    sweep: crate::ellipsoid::SweepAxis,
    fe_m: f64,
    fn_m: f64,
    unit_m: f64,
) -> (CrsModel, u16) {
    use crate::projection_spec::{ProjectionMethod, ProjectionSpec};

    let model = ProjectionSpec {
        method: ProjectionMethod::Geostationary {
            height_m: h_m,
            lon0_deg,
            sweep,
        },
        ellipsoid: ellip,
        metres_per_unit: unit_m,
        false_easting: fe_m / unit_m,
        false_northing: fn_m / unit_m,
    }
    .build_base();
    (model, 0)
}

impl EpsgDef {
    pub fn to_model(&self) -> CrsModel {
        use crate::epsg_extended::ExtMethod as M;
        let method = match self.method {
            Method::Tm => M::Tm,
            Method::Lcc2sp => M::Lcc2sp,
            Method::Lcc1sp => M::Lcc1sp,
            Method::Albers => M::Albers,
            Method::PolarTs => M::PolarTs,
            Method::PolarK => M::PolarK,
            Method::Laea => M::Laea,
            Method::Sinusoidal => M::Sinusoidal,
            Method::Cea => M::Cea,
            Method::EqualEarth => M::EqualEarth,
            Method::OmercA => M::OmercA,
            Method::OmercB => M::OmercB,
        };
        build_projected_model_in_crs_units(
            method,
            Ellipsoid::new(self.a, self.rf),
            unit_metres(self.unit),
            &self.p,
        )
    }
}

/// Clip horizontal and vertical sections of a symmetric projection footprint to the box.
fn sample_lobe_sections(
    acc: &mut EdgeBoundsAcc,
    [x0, y0, x1, y1]: [f64; 4],
    (cx, cy): (f64, f64),
    half_width: impl Fn(f64) -> f64,
    half_height: impl Fn(f64) -> f64,
    project: impl Fn(f64, f64) -> Option<(f64, f64)>,
) {
    let clip = |lo: f64, hi: f64, centre: f64, radius: f64| {
        let start = lo.max(centre - radius);
        let end = hi.min(centre + radius);
        (radius.is_finite() && start <= end).then(|| {
            let middle = centre.clamp(start, end);
            // Split each half so a wrapped 180° longitude interval registers a seam jump.
            [start, start.midpoint(middle), middle, middle.midpoint(end), end]
        })
    };
    for y in [y0, cy.clamp(y0, y1), y1] {
        if let Some(xs) = clip(x0, x1, cx, half_width(y - cy)) {
            acc.walk_polyline(xs.map(|x| (x, y)), &project);
        }
    }
    for x in [x0, cx.clamp(x0, x1), x1] {
        if let Some(ys) = clip(y0, y1, cy, half_height(x - cx)) {
            acc.walk_polyline(ys.map(|y| (x, y)), &project);
        }
    }
}

/// WGS84 ellipsoidal World Mercator (`EPSG:3395`) forward `(lon_deg, lat_deg) -> (x, y)`.
#[inline]
fn world_mercator_forward(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    const A: f64 = 6_378_137.0;
    const E: f64 = 0.081_819_190_842_621_49;
    let lat = lat_deg.clamp(-85.084_059_050_110_45, 85.084_059_050_110_45).to_radians();
    let lon = lon_deg.to_radians();
    let x = A * lon;
    let con = E * lat.sin();
    let ts = (std::f64::consts::FRAC_PI_4 + 0.5 * lat).tan()
        * ((1.0 - con) / (1.0 + con)).powf(0.5 * E);
    let y = A * ts.ln();
    (x, y)
}

/// WGS84 ellipsoidal World Mercator (`EPSG:3395`) inverse `(x, y) -> (lon_deg, lat_deg)`.
#[inline]
fn world_mercator_inverse(x: f64, y: f64) -> (f64, f64) {
    const A: f64 = 6_378_137.0;
    const E: f64 = 0.081_819_190_842_621_49;
    let lon_deg = (x / A).to_degrees();
    let ts = (-y / A).exp();
    let mut phi = std::f64::consts::FRAC_PI_2 - 2.0 * ts.atan();
    for _ in 0..8 {
        let con = E * phi.sin();
        let next = std::f64::consts::FRAC_PI_2
            - 2.0 * (ts * ((1.0 - con) / (1.0 + con)).powf(0.5 * E)).atan();
        if (next - phi).abs() < 1e-13 {
            phi = next;
            break;
        }
        phi = next;
    }
    (lon_deg, phi.to_degrees())
}

/// Fast-path recognition of WGS84 UTM zones (`EPSG:32601..=32660` North, `32701..=32760` South).
fn utm_wgs84_epsg(tm: &TransverseMercator) -> Option<u16> {
    if (tm.unit - 1.0).abs() > 1e-12
        || (tm.k0 - 0.9996).abs() > 1e-12
        || tm.m0.abs() > 1e-9
        || (tm.false_easting - 500_000.0).abs() > 1e-6
    {
        return None;
    }
    let is_south = if tm.false_northing.abs() < 1e-6 {
        false
    } else if (tm.false_northing - 10_000_000.0).abs() < 1e-6 {
        true
    } else {
        return None;
    };
    let n = Ellipsoid::WGS84.f / (2.0 - Ellipsoid::WGS84.f);
    let n2 = n * n;
    let wgs84_rect_a = (Ellipsoid::WGS84.a / (1.0 + n)) * (1.0 + n2 / 4.0 + (n2 * n2) / 64.0);
    if (tm.e - Ellipsoid::WGS84.e).abs() > 1e-12 || (tm.rect_a - wgs84_rect_a).abs() > 1e-4 {
        return None;
    }
    let lon0_deg = tm.lon0.to_degrees();
    let zone_f = (lon0_deg + 183.0) / 6.0;
    let zone = zone_f.round();
    if (zone_f - zone).abs() < 1e-9 && (1.0..=60.0).contains(&zone) {
        let z = zone as u16;
        Some(if is_south { 32700 + z } else { 32600 + z })
    } else {
        None
    }
}

/// Reverse-lookup a projected `CrsModel` in the built-in EPSG table.
fn lookup_epsg_table(model: &CrsModel) -> Option<u16> {
    use crate::epsg_table::{EPSG_TABLE, expand_entry};
    let model_unit = model.linear_unit_metres();
    for &entry in EPSG_TABLE {
        let method_matches = matches!(
            (model, entry.method()),
            (CrsModel::TransverseMercator(_), Method::Tm)
                | (
                    CrsModel::LambertConformalConic(_),
                    Method::Lcc2sp | Method::Lcc1sp
                )
                | (CrsModel::Albers(_), Method::Albers)
                | (
                    CrsModel::PolarStereographic(_),
                    Method::PolarTs | Method::PolarK
                )
                | (CrsModel::Laea(_), Method::Laea)
                | (CrsModel::Sinusoidal(_), Method::Sinusoidal)
                | (CrsModel::CylindricalEqualArea(_), Method::Cea)
                | (CrsModel::EqualEarth(_), Method::EqualEarth)
                | (
                    CrsModel::HotineObliqueMercator(_),
                    Method::OmercA | Method::OmercB
                )
        );
        if !method_matches {
            continue;
        }
        if (unit_metres(entry.unit()) - model_unit).abs() > 1e-12 {
            continue;
        }
        if expand_entry(entry).to_model() == *model {
            return Some(entry.code);
        }
    }
    None
}

/// Reverse-lookup well-known special projected and datum-shifted EPSG codes.
fn lookup_special_epsg(model: &CrsModel) -> Option<u16> {
    const SPECIAL_PROJECTED: &[u16] = &[
        4087, 3832, 3994, 27700, 28992, 2056, 21781, 5514, 5513, 3168, 29702,
    ];
    const SPECIAL_GEOGRAPHIC: &[u16] = &[4277, 4289, 4150, 4267];
    for &code in SPECIAL_PROJECTED {
        if well_known_special_projected_epsg(code).as_ref() == Some(model) {
            return Some(code);
        }
    }
    for code in 26701..=26723 {
        if well_known_special_projected_epsg(code).as_ref() == Some(model) {
            return Some(code);
        }
    }
    SPECIAL_GEOGRAPHIC
        .iter()
        .copied()
        .find(|&code| well_known_special_geographic_epsg(code).as_ref() == Some(model))
}

/// Extract the WKT payload from a GDAL GeoTIFF citation containing `ESRI PE String = PROJCS[...]`.
///
/// GDAL separates multiple citation fields with `|`, so we inspect each pipe-delimited segment
/// case-insensitively for the `ESRI PE String` key.
fn extract_esri_pe_wkt(citation: &str) -> Option<&str> {
    for segment in citation.split('|') {
        let trimmed = segment.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("esri pe string") {
            let after_prefix = &trimmed[trimmed.len() - rest.len()..];
            if let Some(wkt) = after_prefix.trim_start().strip_prefix('=') {
                let wkt = wkt.trim();
                if !wkt.is_empty() {
                    return Some(wkt);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests;
