//! Pure-Rust WMO GRIB2 binary Section 0–7 parser, `.idx`/`.index` manifest parsers,
//! and CF georeferencing metadata synthesis.

use std::collections::BTreeMap;

use cogzilla_proj::{
    Ellipsoid, LambertConformalConic, Mercator, PolarStereographic, normalize_geographic_lon,
};
use serde_json::{Value, json};

use crate::ZarrError;

/// Maximum `.idx` / `.index` manifest size (16 MiB).
pub const MAX_GRIB2_INDEX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum total grid points (`Ni * Nj`) in a single GRIB2 field (32M points = 128 MiB as Float32).
pub const MAX_GRIB2_GRID_POINTS: usize = 32_000_000;
/// Maximum number of GRIB2 messages scanned during sidecar-less fallback.
pub const MAX_GRIB2_SCAN_MESSAGES: usize = 4096;
/// Maximum total header bytes fetched during sidecar-less fallback scan (16 MiB).
pub const MAX_GRIB2_SCAN_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of complex-packing groups (`NG`) allowed in Template 5.2 / 5.3.
pub const MAX_GRIB2_GROUPS: usize = 4_000_000;

/// Decode a WMO GRIB2 big-endian signed-magnitude integer of `1..=4` bytes.
///
/// Per WMO GRIB2 Regulation 92.1.5, the MSB is a sign bit (`1` = negative) and the remaining
/// bits hold the magnitude (not two's complement; `0x8000` decodes to `0`).
pub fn read_signed_mag_be(bytes: &[u8]) -> i64 {
    debug_assert!((1..=4).contains(&bytes.len()));
    let mut raw = 0u32;
    for &b in bytes {
        raw = (raw << 8) | u32::from(b);
    }
    let sign_mask = 1u32 << (bytes.len() * 8 - 1);
    if (raw & sign_mask) != 0 {
        -((raw & !sign_mask) as i64)
    } else {
        raw as i64
    }
}

/// Decode a 16-bit big-endian WMO signed-magnitude integer into `i32`.
#[inline]
pub fn read_i16_sm(bytes: &[u8]) -> i32 {
    let raw = u16::from_be_bytes([bytes[0], bytes[1]]);
    if (raw & 0x8000) != 0 {
        -((raw & 0x7FFF) as i32)
    } else {
        (raw & 0x7FFF) as i32
    }
}

/// Decode a 32-bit big-endian WMO signed-magnitude integer, returning `None` when all bits are 1
/// (`0xFFFF_FFFF`, WMO missing sentinel).
#[inline]
pub fn read_i32_sm_opt(bytes: &[u8]) -> Option<i64> {
    let raw = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if raw == u32::MAX {
        None
    } else if (raw & 0x8000_0000) != 0 {
        Some(-((raw & 0x7FFF_FFFF) as i64))
    } else {
        Some((raw & 0x7FFF_FFFF) as i64)
    }
}

/// Parsed Section 0 header (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Section0 {
    pub discipline: u8,
    pub edition: u8,
    pub total_length: u64,
}

/// Parse the 16-byte GRIB2 Section 0 (`GRIB` magic, edition `2`, `total_length`).
pub fn parse_section0(buf: &[u8], context: &str) -> Result<Section0, ZarrError> {
    if buf.len() < 16 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("truncated GRIB2 Section 0 ({} < 16 bytes)", buf.len()),
        });
    }
    if &buf[0..4] != b"GRIB" {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: "missing 'GRIB' Section 0 magic".into(),
        });
    }
    let discipline = buf[6];
    let edition = buf[7];
    if edition != 2 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("unsupported GRIB edition {edition} (expected edition 2)"),
        });
    }
    let total_length = u64::from_be_bytes(buf[8..16].try_into().unwrap());
    if total_length < 20 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("invalid GRIB2 total_length {total_length} (< 20 bytes)"),
        });
    }
    Ok(Section0 {
        discipline,
        edition,
        total_length,
    })
}

/// Parsed Earth reference system (WMO Code Table 3.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grib2Ellipsoid {
    pub semi_major_axis: f64,
    pub semi_minor_axis: f64,
    pub inverse_flattening: f64,
    pub is_spherical: bool,
}

impl Grib2Ellipsoid {
    pub fn to_proj_ellipsoid(self) -> Ellipsoid {
        Ellipsoid::new(self.semi_major_axis, self.inverse_flattening)
    }

    pub fn insert_cf_attrs(self, attrs: &mut BTreeMap<String, Value>) {
        attrs.insert("semi_major_axis".into(), json!(self.semi_major_axis));
        attrs.insert("semi_minor_axis".into(), json!(self.semi_minor_axis));
        attrs.insert("inverse_flattening".into(), json!(self.inverse_flattening));
        if self.is_spherical {
            attrs.insert("earth_radius".into(), json!(self.semi_major_axis));
        }
    }
}

fn scale_value_u32(scale: u8, scaled: u32) -> Option<f64> {
    if scale == u8::MAX || scaled == u32::MAX {
        return None;
    }
    let s = if (scale & 0x80) != 0 {
        -((scale & 0x7F) as i32)
    } else {
        scale as i32
    };
    Some((scaled as f64) * 10.0_f64.powi(-s))
}

fn parse_earth_shape(sec3: &[u8], context: &str) -> Result<Grib2Ellipsoid, ZarrError> {
    if sec3.len() < 30 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("truncated GRIB2 Section 3 earth shape ({} < 30 bytes)", sec3.len()),
        });
    }
    let shape = sec3[14];
    let scale_r = sec3[15];
    let val_r = u32::from_be_bytes(sec3[16..20].try_into().unwrap());
    let scale_a = sec3[20];
    let val_a = u32::from_be_bytes(sec3[21..25].try_into().unwrap());
    let scale_b = sec3[25];
    let val_b = u32::from_be_bytes(sec3[26..30].try_into().unwrap());

    let sphere = |r: f64| Grib2Ellipsoid {
        semi_major_axis: r,
        semi_minor_axis: r,
        inverse_flattening: 0.0,
        is_spherical: true,
    };
    let oblate = |a: f64, b: f64| {
        let inv_f = if (a - b).abs() < 1e-9 {
            0.0
        } else {
            a / (a - b)
        };
        Grib2Ellipsoid {
            semi_major_axis: a,
            semi_minor_axis: b,
            inverse_flattening: inv_f,
            is_spherical: inv_f == 0.0,
        }
    };

    match shape {
        0 => Ok(sphere(6_367_470.0)),
        1 => Ok(sphere(scale_value_u32(scale_r, val_r).unwrap_or(6_371_229.0))),
        2 => Ok(oblate(6_378_160.0, 6_356_775.0)),
        3 => {
            let a = scale_value_u32(scale_a, val_a).unwrap_or(6_378.137) * 1000.0;
            let b = scale_value_u32(scale_b, val_b).unwrap_or(6_356.752_314_245) * 1000.0;
            Ok(oblate(a, b))
        }
        4 => Ok(Grib2Ellipsoid {
            semi_major_axis: 6_378_137.0,
            semi_minor_axis: 6_356_752.314_140_356,
            inverse_flattening: 298.257_222_101,
            is_spherical: false,
        }),
        5 => Ok(Grib2Ellipsoid {
            semi_major_axis: 6_378_137.0,
            semi_minor_axis: 6_356_752.314_245_179,
            inverse_flattening: 298.257_223_563,
            is_spherical: false,
        }),
        6 => Ok(sphere(6_371_229.0)),
        7 => {
            let a = scale_value_u32(scale_a, val_a).unwrap_or(6_378_137.0);
            let b = scale_value_u32(scale_b, val_b).unwrap_or(6_356_752.314_245);
            Ok(oblate(a, b))
        }
        8 => Ok(sphere(6_371_200.0)),
        9 => Ok(oblate(6_377_563.396, 6_356_256.909)),
        _ => Ok(sphere(6_371_229.0)),
    }
}

/// Normalized Section 3 Scanning Mode flags (WMO Code Table 3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanMode {
    /// True if `-i` (points scan east-to-west, bit 1 `0x80`).
    pub i_neg: bool,
    /// True if `+j` (points scan south-to-north, bit 2 `0x40`).
    pub j_pos: bool,
    /// True if column-major (`+j` consecutive, bit 3 `0x20`).
    pub col_major: bool,
    /// True if boustrophedonic (adjacent rows/cols alternate direction, bit 4 `0x10`).
    pub boustrophedonic: bool,
}

impl ScanMode {
    pub fn from_byte(b: u8) -> Self {
        Self {
            i_neg: (b & 0x80) != 0,
            j_pos: (b & 0x40) != 0,
            col_major: (b & 0x20) != 0,
            boustrophedonic: (b & 0x10) != 0,
        }
    }
}

/// Parsed GRIB2 Grid Definition (Section 3).
#[derive(Debug, Clone)]
pub enum GridGeometry {
    LatLon {
        ni: u32,
        nj: u32,
        la1: f64,
        lo1: f64,
        la2: f64,
        lo2: f64,
        di: f64,
        dj: f64,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
    RotatedLatLon {
        ni: u32,
        nj: u32,
        la1: f64,
        lo1: f64,
        di: f64,
        dj: f64,
        lat_south_pole: f64,
        lon_south_pole: f64,
        angle_of_rotation: f64,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
    GaussianLatLon {
        ni: u32,
        nj: u32,
        la1: f64,
        lo1: f64,
        la2: f64,
        lo2: f64,
        di: f64,
        n_parallels: u32,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
    Mercator {
        ni: u32,
        nj: u32,
        la1: f64,
        lo1: f64,
        lad: f64,
        la2: f64,
        lo2: f64,
        dx_m: f64,
        dy_m: f64,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
    PolarStereographic {
        ni: u32,
        nj: u32,
        la1: f64,
        lo1: f64,
        lad: f64,
        lov: f64,
        dx_m: f64,
        dy_m: f64,
        south_pole: bool,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
    LambertConformal {
        ni: u32,
        nj: u32,
        la1: f64,
        lo1: f64,
        lad: f64,
        lov: f64,
        latin1: f64,
        latin2: f64,
        dx_m: f64,
        dy_m: f64,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
    Geostationary {
        ni: u32,
        nj: u32,
        lap: f64,
        lop: f64,
        dx_grid: f64,
        dy_grid: f64,
        xp: f64,
        yp: f64,
        nr_earth_radii: f64,
        scan: ScanMode,
        ellipsoid: Grib2Ellipsoid,
    },
}

impl GridGeometry {
    pub fn dimensions(&self) -> (u32, u32) {
        match *self {
            Self::LatLon { ni, nj, .. }
            | Self::RotatedLatLon { ni, nj, .. }
            | Self::GaussianLatLon { ni, nj, .. }
            | Self::Mercator { ni, nj, .. }
            | Self::PolarStereographic { ni, nj, .. }
            | Self::LambertConformal { ni, nj, .. }
            | Self::Geostationary { ni, nj, .. } => (ni, nj),
        }
    }

    pub fn scan_mode(&self) -> ScanMode {
        match *self {
            Self::LatLon { scan, .. }
            | Self::RotatedLatLon { scan, .. }
            | Self::GaussianLatLon { scan, .. }
            | Self::Mercator { scan, .. }
            | Self::PolarStereographic { scan, .. }
            | Self::LambertConformal { scan, .. }
            | Self::Geostationary { scan, .. } => scan,
        }
    }

    pub fn is_geographic(&self) -> bool {
        matches!(self, Self::LatLon { .. } | Self::GaussianLatLon { .. })
    }

    pub fn spatial_dim_names(&self) -> (&'static str, &'static str) {
        if self.is_geographic() {
            ("lat", "lon")
        } else {
            ("y", "x")
        }
    }

    /// Synthesize CF `grid_mapping` attributes and 1-D `(y_vals, x_vals)` coordinate arrays
    /// aligned pixel-for-pixel with Section 7 output after `+i` scan-mode normalization.
    pub fn to_cf_coords_and_crs(&self) -> Result<(BTreeMap<String, Value>, Vec<f64>, Vec<f64>), ZarrError> {
        let mut gm = BTreeMap::new();
        match *self {
            Self::LatLon {
                ni,
                nj,
                la1,
                lo1,
                la2,
                lo2,
                di,
                dj,
                scan,
                ellipsoid,
            } => {
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert("grid_mapping_name".into(), json!("latitude_longitude"));
                let step_i = if di > 0.0 {
                    di
                } else if ni > 1 {
                    let mut span = lo2 - lo1;
                    if span <= 0.0 {
                        span += 360.0;
                    }
                    span.abs() / (ni - 1) as f64
                } else {
                    1.0
                };
                let step_j = if dj > 0.0 {
                    dj
                } else if nj > 1 {
                    (la2 - la1).abs() / (nj - 1) as f64
                } else {
                    1.0
                };
                let lon0 = if scan.i_neg {
                    lo1 - (ni.saturating_sub(1) as f64) * step_i
                } else {
                    lo1
                };
                let x: Vec<f64> = (0..ni).map(|c| lon0 + (c as f64) * step_i).collect();
                let y: Vec<f64> = (0..nj)
                    .map(|r| {
                        if scan.j_pos {
                            la1 + (r as f64) * step_j
                        } else {
                            la1 - (r as f64) * step_j
                        }
                    })
                    .collect();
                Ok((gm, y, x))
            }
            Self::RotatedLatLon {
                ni,
                nj,
                la1,
                lo1,
                di,
                dj,
                lat_south_pole,
                lon_south_pole,
                angle_of_rotation,
                scan,
                ellipsoid,
            } => {
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert(
                    "grid_mapping_name".into(),
                    json!("rotated_latitude_longitude"),
                );
                gm.insert("grid_north_pole_latitude".into(), json!(-lat_south_pole));
                let np_lon = normalize_geographic_lon(lon_south_pole + 180.0).unwrap_or(0.0);
                gm.insert("grid_north_pole_longitude".into(), json!(np_lon));
                gm.insert("north_pole_grid_longitude".into(), json!(-angle_of_rotation));
                let lon0 = if scan.i_neg {
                    lo1 - (ni.saturating_sub(1) as f64) * di
                } else {
                    lo1
                };
                let x: Vec<f64> = (0..ni).map(|c| lon0 + (c as f64) * di).collect();
                let y: Vec<f64> = (0..nj)
                    .map(|r| if scan.j_pos { la1 + (r as f64) * dj } else { la1 - (r as f64) * dj })
                    .collect();
                Ok((gm, y, x))
            }
            Self::GaussianLatLon {
                ni,
                nj,
                la1,
                lo1,
                lo2,
                di,
                n_parallels,
                scan,
                ellipsoid,
                ..
            } => {
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert("grid_mapping_name".into(), json!("latitude_longitude"));
                let step_i = if di > 0.0 {
                    di
                } else if ni > 1 {
                    let mut span = lo2 - lo1;
                    if span <= 0.0 {
                        span += 360.0;
                    }
                    span.abs() / (ni - 1) as f64
                } else {
                    1.0
                };
                let lon0 = if scan.i_neg {
                    lo1 - (ni.saturating_sub(1) as f64) * step_i
                } else {
                    lo1
                };
                let x: Vec<f64> = (0..ni).map(|c| lon0 + (c as f64) * step_i).collect();
                let mut lats = gaussian_latitudes(n_parallels.max(1) as usize, scan.j_pos);
                if lats.len() != nj as usize {
                    // Sub-grid Gaussian slice: pick nearest matching count starting near la1.
                    if let Some(start) = lats
                        .iter()
                        .enumerate()
                        .min_by(|a, b| (a.1 - la1).abs().total_cmp(&(b.1 - la1).abs()))
                        .map(|(i, _)| i)
                    {
                        let end = (start + nj as usize).min(lats.len());
                        lats = lats[start..end].to_vec();
                    }
                    if lats.len() != nj as usize {
                        let step = if nj > 1 { 180.0 / nj as f64 } else { 1.0 };
                        lats = (0..nj)
                            .map(|r| if scan.j_pos { la1 + r as f64 * step } else { la1 - r as f64 * step })
                            .collect();
                    }
                }
                Ok((gm, lats, x))
            }
            Self::Mercator {
                ni,
                nj,
                la1,
                lo1,
                lad,
                la2: _,
                lo2,
                dx_m,
                dy_m,
                scan,
                ellipsoid,
            } => {
                let lon0 = if lo1 < 180.0 && lo2 > 180.0 {
                    180.0
                } else {
                    0.0
                };
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert("grid_mapping_name".into(), json!("mercator"));
                gm.insert("standard_parallel".into(), json!(lad));
                gm.insert("longitude_of_projection_origin".into(), json!(lon0));
                gm.insert("false_easting".into(), json!(0.0));
                gm.insert("false_northing".into(), json!(0.0));

                let proj = Mercator::new_2sp(ellipsoid.to_proj_ellipsoid(), lad, lon0, 0.0, 0.0);
                let lo1_wrapped = normalize_geographic_lon(lo1).unwrap_or(lo1);
                let (x_first, y_first) = proj.forward(lo1_wrapped.to_radians(), la1.to_radians());
                let x0 = if scan.i_neg {
                    x_first - (ni.saturating_sub(1) as f64) * dx_m
                } else {
                    x_first
                };
                let x: Vec<f64> = (0..ni).map(|c| x0 + (c as f64) * dx_m).collect();
                let y: Vec<f64> = (0..nj)
                    .map(|r| {
                        if scan.j_pos {
                            y_first + (r as f64) * dy_m
                        } else {
                            y_first - (r as f64) * dy_m
                        }
                    })
                    .collect();
                Ok((gm, y, x))
            }
            Self::PolarStereographic {
                ni,
                nj,
                la1,
                lo1,
                lad,
                lov,
                dx_m,
                dy_m,
                south_pole,
                scan,
                ellipsoid,
            } => {
                let lat_ts = if south_pole && lad > 0.0 { -lad } else { lad };
                let lat0 = if south_pole { -90.0 } else { 90.0 };
                let lov_norm = normalize_geographic_lon(lov).unwrap_or(lov);
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert("grid_mapping_name".into(), json!("polar_stereographic"));
                gm.insert("latitude_of_projection_origin".into(), json!(lat0));
                gm.insert(
                    "straight_vertical_longitude_from_pole".into(),
                    json!(lov_norm),
                );
                gm.insert("standard_parallel".into(), json!(lat_ts));
                gm.insert("false_easting".into(), json!(0.0));
                gm.insert("false_northing".into(), json!(0.0));

                let proj = PolarStereographic::new(
                    ellipsoid.to_proj_ellipsoid(),
                    lat_ts,
                    lov_norm,
                    0.0,
                    0.0,
                );
                let lo1_norm = normalize_geographic_lon(lo1).unwrap_or(lo1);
                let (x_first, y_first) = proj.forward(lo1_norm.to_radians(), la1.to_radians());
                let x0 = if scan.i_neg {
                    x_first - (ni.saturating_sub(1) as f64) * dx_m
                } else {
                    x_first
                };
                let x: Vec<f64> = (0..ni).map(|c| x0 + (c as f64) * dx_m).collect();
                let y: Vec<f64> = (0..nj)
                    .map(|r| {
                        if scan.j_pos {
                            y_first + (r as f64) * dy_m
                        } else {
                            y_first - (r as f64) * dy_m
                        }
                    })
                    .collect();
                Ok((gm, y, x))
            }
            Self::LambertConformal {
                ni,
                nj,
                la1,
                lo1,
                lad,
                lov,
                latin1,
                latin2,
                dx_m,
                dy_m,
                scan,
                ellipsoid,
            } => {
                let lov_norm = normalize_geographic_lon(lov).unwrap_or(lov);
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert("grid_mapping_name".into(), json!("lambert_conformal_conic"));
                gm.insert("latitude_of_projection_origin".into(), json!(lad));
                gm.insert("longitude_of_central_meridian".into(), json!(lov_norm));
                gm.insert("standard_parallel".into(), json!([latin1, latin2]));
                gm.insert("false_easting".into(), json!(0.0));
                gm.insert("false_northing".into(), json!(0.0));

                let proj = LambertConformalConic::new_2sp(
                    ellipsoid.to_proj_ellipsoid(),
                    latin1,
                    latin2,
                    lad,
                    lov_norm,
                    0.0,
                    0.0,
                );
                let lo1_norm = normalize_geographic_lon(lo1).unwrap_or(lo1);
                let (x_first, y_first) = proj.forward(lo1_norm.to_radians(), la1.to_radians());
                let x0 = if scan.i_neg {
                    x_first - (ni.saturating_sub(1) as f64) * dx_m
                } else {
                    x_first
                };
                let x: Vec<f64> = (0..ni).map(|c| x0 + (c as f64) * dx_m).collect();
                let y: Vec<f64> = (0..nj)
                    .map(|r| {
                        if scan.j_pos {
                            y_first + (r as f64) * dy_m
                        } else {
                            y_first - (r as f64) * dy_m
                        }
                    })
                    .collect();
                Ok((gm, y, x))
            }
            Self::Geostationary {
                ni,
                nj,
                lap,
                lop,
                dx_grid,
                dy_grid,
                xp,
                yp,
                nr_earth_radii,
                scan,
                ellipsoid,
            } => {
                ellipsoid.insert_cf_attrs(&mut gm);
                gm.insert("grid_mapping_name".into(), json!("geostationary"));
                gm.insert("latitude_of_projection_origin".into(), json!(lap));
                gm.insert(
                    "longitude_of_projection_origin".into(),
                    json!(normalize_geographic_lon(lop).unwrap_or(lop)),
                );
                let h = ellipsoid.semi_major_axis * (nr_earth_radii - 1.0).max(0.0);
                gm.insert("perspective_point_height".into(), json!(h));
                gm.insert("sweep_angle_axis".into(), json!("y"));
                gm.insert("false_easting".into(), json!(0.0));
                gm.insert("false_northing".into(), json!(0.0));

                // Angular scanning step in radians (approximate apparent Earth angular diameter 2*asin(1/Nr)).
                let angular_diam = if nr_earth_radii > 1.0 {
                    2.0 * (1.0 / nr_earth_radii).asin()
                } else {
                    0.3
                };
                let d_rad_x = if dx_grid > 0.0 { angular_diam / dx_grid } else { 1e-4 };
                let d_rad_y = if dy_grid > 0.0 { angular_diam / dy_grid } else { 1e-4 };
                let step_x_m = d_rad_x * h;
                let step_y_m = d_rad_y * h;
                let x_first = -xp * step_x_m;
                let y_first = if scan.j_pos { -yp * step_y_m } else { yp * step_y_m };
                let x0 = if scan.i_neg {
                    x_first - (ni.saturating_sub(1) as f64) * step_x_m
                } else {
                    x_first
                };
                let x: Vec<f64> = (0..ni).map(|c| x0 + (c as f64) * step_x_m).collect();
                let y: Vec<f64> = (0..nj)
                    .map(|r| {
                        if scan.j_pos {
                            y_first + (r as f64) * step_y_m
                        } else {
                            y_first - (r as f64) * step_y_m
                        }
                    })
                    .collect();
                Ok((gm, y, x))
            }
        }
    }
}

/// Compute `2 * n_parallels` Gauss-Legendre latitude coordinates in degrees (`[-90, 90]`).
fn gaussian_latitudes(n_parallels: usize, south_to_north: bool) -> Vec<f64> {
    let n = n_parallels.saturating_mul(2);
    if n == 0 {
        return Vec::new();
    }
    let mut lats = vec![0.0_f64; n];
    let nf = n as f64;
    for i in 0..n_parallels {
        // Initial Chebyshev/asymptotic approximation for the i-th positive root of P_n(x).
        let mut x = (std::f64::consts::PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
        for _ in 0..16 {
            let mut p0 = 1.0_f64;
            let mut p1 = x;
            for k in 2..=n {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-14 {
                break;
            }
        }
        let lat_deg = x.asin().to_degrees();
        if south_to_north {
            lats[i] = -lat_deg;
            lats[n - 1 - i] = lat_deg;
        } else {
            lats[i] = lat_deg;
            lats[n - 1 - i] = -lat_deg;
        }
    }
    lats
}

fn validate_grid_points(ni: u32, nj: u32, context: &str) -> Result<(), ZarrError> {
    if ni == 0 || nj == 0 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("invalid GRIB2 grid dimensions {ni}x{nj}"),
        });
    }
    let points = (ni as usize)
        .checked_mul(nj as usize)
        .ok_or(ZarrError::CapExceeded {
            kind: "grib2_grid_points",
            computed: usize::MAX,
            cap: MAX_GRIB2_GRID_POINTS,
        })?;
    if points > MAX_GRIB2_GRID_POINTS {
        return Err(ZarrError::CapExceeded {
            kind: "grib2_grid_points",
            computed: points,
            cap: MAX_GRIB2_GRID_POINTS,
        });
    }
    Ok(())
}

/// Parse GRIB2 Section 3 into [`GridGeometry`], validating grid point cap before allocation.
pub fn parse_section3(sec3: &[u8], context: &str) -> Result<GridGeometry, ZarrError> {
    if sec3.len() < 14 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("truncated GRIB2 Section 3 ({} < 14 bytes)", sec3.len()),
        });
    }
    if sec3[5] != 0 {
        return Err(ZarrError::UnsupportedCrs {
            crs: format!("grib2:grid_source_{}", sec3[5]),
            detail: "predetermined or unsupported GRIB2 Section 3 grid source".into(),
        });
    }
    if sec3[10] != 0 {
        return Err(ZarrError::IrregularGrid {
            dim: "x".into(),
            index: 0,
            detail: "quasi-regular/thinned GRIB2 grids are not supported".into(),
        });
    }
    let template = u16::from_be_bytes([sec3[12], sec3[13]]);
    let ellipsoid = parse_earth_shape(sec3, context)?;

    match template {
        0 | 1 | 40 => {
            let min_len = if template == 1 { 84 } else { 72 };
            if sec3.len() < min_len {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: context.to_string(),
                    detail: format!(
                        "truncated Grid Template 3.{template} ({} < {min_len} bytes)",
                        sec3.len()
                    ),
                });
            }
            let ni = u32::from_be_bytes(sec3[30..34].try_into().unwrap());
            let nj = u32::from_be_bytes(sec3[34..38].try_into().unwrap());
            validate_grid_points(ni, nj, context)?;
            let basic = u32::from_be_bytes(sec3[38..42].try_into().unwrap());
            let subdiv = u32::from_be_bytes(sec3[42..46].try_into().unwrap());
            let unit = if basic == 0 || basic == u32::MAX || subdiv == 0 || subdiv == u32::MAX {
                1e-6
            } else {
                (basic as f64) / (subdiv as f64)
            };
            let la1 = read_i32_sm_opt(&sec3[46..50]).unwrap_or(0) as f64 * unit;
            let lo1 = read_i32_sm_opt(&sec3[50..54]).unwrap_or(0) as f64 * unit;
            let la2 = read_i32_sm_opt(&sec3[55..59]).unwrap_or(0) as f64 * unit;
            let lo2 = read_i32_sm_opt(&sec3[59..63]).unwrap_or(0) as f64 * unit;
            let di_raw = u32::from_be_bytes(sec3[63..67].try_into().unwrap());
            let dj_raw = u32::from_be_bytes(sec3[67..71].try_into().unwrap());
            let di = if di_raw == u32::MAX { 0.0 } else { di_raw as f64 * unit };
            let scan = ScanMode::from_byte(sec3[71]);
            if template == 0 {
                let dj = if dj_raw == u32::MAX { 0.0 } else { dj_raw as f64 * unit };
                Ok(GridGeometry::LatLon {
                    ni,
                    nj,
                    la1,
                    lo1,
                    la2,
                    lo2,
                    di,
                    dj,
                    scan,
                    ellipsoid,
                })
            } else if template == 1 {
                let dj = if dj_raw == u32::MAX { 0.0 } else { dj_raw as f64 * unit };
                let lat_south_pole = read_i32_sm_opt(&sec3[72..76]).unwrap_or(-90_000_000) as f64 * unit;
                let lon_south_pole = read_i32_sm_opt(&sec3[76..80]).unwrap_or(0) as f64 * unit;
                let angle_of_rotation = f32::from_be_bytes(sec3[80..84].try_into().unwrap()) as f64;
                Ok(GridGeometry::RotatedLatLon {
                    ni,
                    nj,
                    la1,
                    lo1,
                    di,
                    dj,
                    lat_south_pole,
                    lon_south_pole,
                    angle_of_rotation: if angle_of_rotation.is_finite() { angle_of_rotation } else { 0.0 },
                    scan,
                    ellipsoid,
                })
            } else {
                Ok(GridGeometry::GaussianLatLon {
                    ni,
                    nj,
                    la1,
                    lo1,
                    la2,
                    lo2,
                    di,
                    n_parallels: dj_raw,
                    scan,
                    ellipsoid,
                })
            }
        }
        10 => {
            if sec3.len() < 72 {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: context.to_string(),
                    detail: format!("truncated Grid Template 3.10 ({} < 72 bytes)", sec3.len()),
                });
            }
            let ni = u32::from_be_bytes(sec3[30..34].try_into().unwrap());
            let nj = u32::from_be_bytes(sec3[34..38].try_into().unwrap());
            validate_grid_points(ni, nj, context)?;
            let la1 = read_i32_sm_opt(&sec3[38..42]).unwrap_or(0) as f64 * 1e-6;
            let lo1 = read_i32_sm_opt(&sec3[42..46]).unwrap_or(0) as f64 * 1e-6;
            let lad = read_i32_sm_opt(&sec3[47..51]).unwrap_or(0) as f64 * 1e-6;
            let la2 = read_i32_sm_opt(&sec3[51..55]).unwrap_or(0) as f64 * 1e-6;
            let lo2 = read_i32_sm_opt(&sec3[55..59]).unwrap_or(0) as f64 * 1e-6;
            let scan = ScanMode::from_byte(sec3[59]);
            let dx_m = u32::from_be_bytes(sec3[64..68].try_into().unwrap()) as f64 * 1e-3;
            let dy_m = u32::from_be_bytes(sec3[68..72].try_into().unwrap()) as f64 * 1e-3;
            Ok(GridGeometry::Mercator {
                ni,
                nj,
                la1,
                lo1,
                lad,
                la2,
                lo2,
                dx_m,
                dy_m,
                scan,
                ellipsoid,
            })
        }
        20 => {
            if sec3.len() < 65 {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: context.to_string(),
                    detail: format!("truncated Grid Template 3.20 ({} < 65 bytes)", sec3.len()),
                });
            }
            let ni = u32::from_be_bytes(sec3[30..34].try_into().unwrap());
            let nj = u32::from_be_bytes(sec3[34..38].try_into().unwrap());
            validate_grid_points(ni, nj, context)?;
            let la1 = read_i32_sm_opt(&sec3[38..42]).unwrap_or(0) as f64 * 1e-6;
            let lo1 = read_i32_sm_opt(&sec3[42..46]).unwrap_or(0) as f64 * 1e-6;
            let lad = read_i32_sm_opt(&sec3[47..51]).unwrap_or(60_000_000) as f64 * 1e-6;
            let lov = read_i32_sm_opt(&sec3[51..55]).unwrap_or(0) as f64 * 1e-6;
            let dx_m = u32::from_be_bytes(sec3[55..59].try_into().unwrap()) as f64 * 1e-3;
            let dy_m = u32::from_be_bytes(sec3[59..63].try_into().unwrap()) as f64 * 1e-3;
            let south_pole = (sec3[63] & 0x80) != 0;
            let scan = ScanMode::from_byte(sec3[64]);
            Ok(GridGeometry::PolarStereographic {
                ni,
                nj,
                la1,
                lo1,
                lad,
                lov,
                dx_m,
                dy_m,
                south_pole,
                scan,
                ellipsoid,
            })
        }
        30 => {
            if sec3.len() < 81 {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: context.to_string(),
                    detail: format!("truncated Grid Template 3.30 ({} < 81 bytes)", sec3.len()),
                });
            }
            let ni = u32::from_be_bytes(sec3[30..34].try_into().unwrap());
            let nj = u32::from_be_bytes(sec3[34..38].try_into().unwrap());
            validate_grid_points(ni, nj, context)?;
            let la1 = read_i32_sm_opt(&sec3[38..42]).unwrap_or(0) as f64 * 1e-6;
            let lo1 = read_i32_sm_opt(&sec3[42..46]).unwrap_or(0) as f64 * 1e-6;
            let lad = read_i32_sm_opt(&sec3[47..51]).unwrap_or(0) as f64 * 1e-6;
            let lov = read_i32_sm_opt(&sec3[51..55]).unwrap_or(0) as f64 * 1e-6;
            let dx_m = u32::from_be_bytes(sec3[55..59].try_into().unwrap()) as f64 * 1e-3;
            let dy_m = u32::from_be_bytes(sec3[59..63].try_into().unwrap()) as f64 * 1e-3;
            let scan = ScanMode::from_byte(sec3[64]);
            let latin1 = read_i32_sm_opt(&sec3[65..69]).unwrap_or(0) as f64 * 1e-6;
            let latin2 = read_i32_sm_opt(&sec3[69..73]).unwrap_or(0) as f64 * 1e-6;
            Ok(GridGeometry::LambertConformal {
                ni,
                nj,
                la1,
                lo1,
                lad,
                lov,
                latin1,
                latin2,
                dx_m,
                dy_m,
                scan,
                ellipsoid,
            })
        }
        90 => {
            if sec3.len() < 72 {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: context.to_string(),
                    detail: format!("truncated Grid Template 3.90 ({} < 72 bytes)", sec3.len()),
                });
            }
            let ni = u32::from_be_bytes(sec3[30..34].try_into().unwrap());
            let nj = u32::from_be_bytes(sec3[34..38].try_into().unwrap());
            validate_grid_points(ni, nj, context)?;
            let lap = read_i32_sm_opt(&sec3[38..42]).unwrap_or(0) as f64 * 1e-6;
            let lop = read_i32_sm_opt(&sec3[42..46]).unwrap_or(0) as f64 * 1e-6;
            let dx_grid = u32::from_be_bytes(sec3[47..51].try_into().unwrap()) as f64;
            let dy_grid = u32::from_be_bytes(sec3[51..55].try_into().unwrap()) as f64;
            let xp = read_i32_sm_opt(&sec3[55..59]).unwrap_or(0) as f64 * 1e-3;
            let yp = read_i32_sm_opt(&sec3[59..63]).unwrap_or(0) as f64 * 1e-3;
            let scan = ScanMode::from_byte(sec3[63]);
            let nr_raw = u32::from_be_bytes(sec3[68..72].try_into().unwrap());
            let nr_earth_radii = if nr_raw == u32::MAX { 6.6107 } else { nr_raw as f64 * 1e-6 };
            Ok(GridGeometry::Geostationary {
                ni,
                nj,
                lap,
                lop,
                dx_grid,
                dy_grid,
                xp,
                yp,
                nr_earth_radii,
                scan,
                ellipsoid,
            })
        }
        other => Err(ZarrError::UnsupportedCrs {
            crs: format!("grib2:template_3.{other}"),
            detail: format!("unsupported GRIB2 Grid Definition Template 3.{other}"),
        }),
    }
}

/// Parsed submessage slices inside a single GRIB2 message.
#[derive(Debug, Clone)]
pub struct SubmessageSections<'a> {
    pub discipline: u8,
    pub sec1: Option<&'a [u8]>,
    pub sec3: &'a [u8],
    pub sec4: &'a [u8],
    pub sec5: &'a [u8],
    pub sec6: &'a [u8],
    pub sec7: &'a [u8],
    /// Inherited or inline bitmap bytes (`None` when octet 6 == `255`).
    pub active_bitmap: Option<&'a [u8]>,
}

/// Walk Sections 1..=7 of a complete GRIB2 message and return the `target_submessage` (0-based),
/// preserving inherited Section 3 grid definitions and Section 6 (`254`) bitmaps across
/// submessages within the same envelope.
pub fn extract_submessage<'a>(
    msg: &'a [u8],
    target_submessage: usize,
    context: &str,
) -> Result<SubmessageSections<'a>, ZarrError> {
    let sec0 = parse_section0(msg, context)?;
    if (msg.len() as u64) < sec0.total_length {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!(
                "truncated GRIB2 message: got {} bytes, Section 0 declares {}",
                msg.len(),
                sec0.total_length
            ),
        });
    }
    let end_limit = sec0.total_length as usize;
    if end_limit >= 4 && &msg[end_limit - 4..end_limit] != b"7777" {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: "missing '7777' GRIB2 Section 8 end marker".into(),
        });
    }

    let mut pos = 16usize;
    let mut cur_sec1: Option<&'a [u8]> = None;
    let mut cur_sec3: Option<&'a [u8]> = None;
    let mut cur_sec4: Option<&'a [u8]> = None;
    let mut cur_sec5: Option<&'a [u8]> = None;
    let mut cur_sec6: Option<&'a [u8]> = None;
    let mut prev_bitmap: Option<&'a [u8]> = None;
    let mut cur_bitmap: Option<&'a [u8]> = None;
    let mut sub_idx = 0usize;

    while pos + 4 <= end_limit {
        if &msg[pos..pos + 4] == b"7777" {
            break;
        }
        if pos + 5 > end_limit {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: "truncated GRIB2 section header".into(),
            });
        }
        let sec_len = u32::from_be_bytes(msg[pos..pos + 4].try_into().unwrap()) as usize;
        let sec_num = msg[pos + 4];
        if sec_len < 5 || pos.checked_add(sec_len).is_none_or(|e| e > end_limit) {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: format!("invalid GRIB2 Section {sec_num} length {sec_len}"),
            });
        }
        let sec = &msg[pos..pos + sec_len];
        pos += sec_len;

        match sec_num {
            1 => cur_sec1 = Some(sec),
            2 => {} // Local Use Section
            3 => cur_sec3 = Some(sec),
            4 => cur_sec4 = Some(sec),
            5 => cur_sec5 = Some(sec),
            6 => {
                if sec.len() < 6 {
                    return Err(ZarrError::Codec {
                        codec: "grib2".into(),
                        chunk_key: context.to_string(),
                        detail: "truncated GRIB2 Section 6".into(),
                    });
                }
                let indicator = sec[5];
                match indicator {
                    0 => {
                        let bm = &sec[6..];
                        prev_bitmap = Some(bm);
                        cur_bitmap = Some(bm);
                    }
                    254 => {
                        let bm = prev_bitmap.ok_or_else(|| ZarrError::Codec {
                            codec: "grib2".into(),
                            chunk_key: context.to_string(),
                            detail: "Section 6 indicator 254 (reuse bitmap) with no prior bitmap".into(),
                        })?;
                        cur_bitmap = Some(bm);
                    }
                    255 => cur_bitmap = None,
                    other => {
                        return Err(ZarrError::Codec {
                            codec: "grib2".into(),
                            chunk_key: context.to_string(),
                            detail: format!("unsupported GRIB2 Section 6 bitmap indicator {other}"),
                        });
                    }
                }
                cur_sec6 = Some(sec);
            }
            7 => {
                if sub_idx == target_submessage {
                    let sec3 = cur_sec3.ok_or_else(|| ZarrError::Codec {
                        codec: "grib2".into(),
                        chunk_key: context.to_string(),
                        detail: "GRIB2 submessage missing Section 3".into(),
                    })?;
                    let sec4 = cur_sec4.ok_or_else(|| ZarrError::Codec {
                        codec: "grib2".into(),
                        chunk_key: context.to_string(),
                        detail: "GRIB2 submessage missing Section 4".into(),
                    })?;
                    let sec5 = cur_sec5.ok_or_else(|| ZarrError::Codec {
                        codec: "grib2".into(),
                        chunk_key: context.to_string(),
                        detail: "GRIB2 submessage missing Section 5".into(),
                    })?;
                    let sec6 = cur_sec6.ok_or_else(|| ZarrError::Codec {
                        codec: "grib2".into(),
                        chunk_key: context.to_string(),
                        detail: "GRIB2 submessage missing Section 6".into(),
                    })?;
                    return Ok(SubmessageSections {
                        discipline: sec0.discipline,
                        sec1: cur_sec1,
                        sec3,
                        sec4,
                        sec5,
                        sec6,
                        sec7: sec,
                        active_bitmap: cur_bitmap,
                    });
                }
                sub_idx += 1;
            }
            _ => {}
        }
    }

    Err(ZarrError::Codec {
        codec: "grib2".into(),
        chunk_key: context.to_string(),
        detail: format!("GRIB2 submessage index {target_submessage} not found in message"),
    })
}

/// Normalized entry describing one 2-D field inside a GRIB2 store.
#[derive(Debug, Clone, PartialEq)]
pub struct Grib2FieldEntry {
    pub offset: u64,
    pub length: Option<u64>,
    pub submessage_index: usize,
    pub short_name: String,
    pub level_key: String,
    pub level_dim: Option<String>,
    pub level_value: Option<f64>,
    pub level_units: Option<String>,
    pub step_hours: Option<f64>,
    pub member: Option<String>,
    pub ref_time: Option<String>,
}

/// Parse a NOAA `.idx` manifest into [`Grib2FieldEntry`] items.
pub fn parse_noaa_idx(text: &str, context: &str) -> Result<Vec<Grib2FieldEntry>, ZarrError> {
    let mut entries = Vec::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(':').collect();
        if parts.len() < 5 {
            return Err(ZarrError::BadField {
                field: "grib2_idx",
                detail: format!("invalid NOAA .idx line {} in {context:?}: {line:?}", line_no + 1),
            });
        }
        let id_str = parts[0].trim();
        let explicit_sub = id_str
            .split_once('.')
            .and_then(|(_, s)| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .map(|n| n - 1);
        let offset = parts[1].trim().parse::<u64>().map_err(|e| ZarrError::BadField {
            field: "grib2_idx",
            detail: format!("invalid byte offset on .idx line {}: {e}", line_no + 1),
        })?;
        let ref_time = parts[2]
            .trim()
            .strip_prefix("d=")
            .and_then(format_compact_date);
        let short_name = sanitize_var_token(parts[3].trim());
        let level_str = parts[4].trim();
        let (level_key, level_dim, level_value, level_units) = classify_noaa_level(level_str);
        let step_hours = parts.get(5).and_then(|s| parse_noaa_fcst_step(s.trim()));
        let member = parts
            .get(6..)
            .and_then(|tail| tail.iter().find_map(|tok| parse_noaa_member(tok.trim())));

        entries.push(Grib2FieldEntry {
            offset,
            length: None,
            submessage_index: explicit_sub.unwrap_or(0),
            short_name,
            level_key,
            level_dim,
            level_value,
            level_units,
            step_hours,
            member,
            ref_time,
        });
    }

    if entries.is_empty() {
        return Err(ZarrError::NotAZarrStore {
            searched: "GRIB2 .idx entries",
        });
    }

    finalize_idx_offsets_and_submessages(&mut entries);
    Ok(entries)
}

/// Parse an ECMWF `.index` JSON-lines manifest into [`Grib2FieldEntry`] items.
pub fn parse_ecmwf_index(text: &str, context: &str) -> Result<Vec<Grib2FieldEntry>, ZarrError> {
    let mut entries = Vec::new();
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(line).map_err(|e| ZarrError::BadField {
            field: "grib2_index",
            detail: format!(
                "invalid JSON on ECMWF .index line {} of {context:?}: {e}",
                line_no + 1
            ),
        })?;
        let obj = val.as_object().ok_or(ZarrError::BadField {
            field: "grib2_index",
            detail: format!("ECMWF .index line {} must be a JSON object", line_no + 1),
        })?;
        let offset = obj
            .get("_offset")
            .and_then(Value::as_u64)
            .ok_or(ZarrError::MissingField { field: "_offset" })?;
        let length = obj
            .get("_length")
            .and_then(Value::as_u64)
            .ok_or(ZarrError::MissingField { field: "_length" })?;

        let short_name = obj
            .get("param")
            .and_then(Value::as_str)
            .map(sanitize_var_token)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("param_{line_no}"));
        let levtype = obj.get("levtype").and_then(Value::as_str).unwrap_or("sfc");
        let levelist = obj.get("levelist").and_then(json_num_or_str_f64);
        let (level_key, level_dim, level_value, level_units) =
            classify_ecmwf_level(levtype, levelist);
        let step_hours = obj.get("step").and_then(parse_json_step_hours);
        let member = obj.get("number").and_then(json_scalar_string);
        let ref_time = match (
            obj.get("date").and_then(json_scalar_string),
            obj.get("time").and_then(json_scalar_string),
        ) {
            (Some(d), Some(t)) => format_compact_date(&format!("{d}{t}")),
            (Some(d), None) => format_compact_date(&d),
            _ => None,
        };

        entries.push(Grib2FieldEntry {
            offset,
            length: Some(length),
            submessage_index: 0,
            short_name,
            level_key,
            level_dim,
            level_value,
            level_units,
            step_hours,
            member,
            ref_time,
        });
    }

    if entries.is_empty() {
        return Err(ZarrError::NotAZarrStore {
            searched: "GRIB2 .index JSON-lines entries",
        });
    }

    // Disambiguate shared-offset entries if an ECMWF index ever groups submessages.
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for e in &mut entries {
        let c = counts.entry(e.offset).or_insert(0);
        e.submessage_index = *c;
        *c += 1;
    }

    Ok(entries)
}

fn finalize_idx_offsets_and_submessages(entries: &mut [Grib2FieldEntry]) {
    let mut distinct_offsets: Vec<u64> = entries.iter().map(|e| e.offset).collect();
    distinct_offsets.sort_unstable();
    distinct_offsets.dedup();

    // Assign submessage indices sequentially per offset when `.1`/`.2` wasn't explicit.
    let mut seen_at_offset: BTreeMap<u64, usize> = BTreeMap::new();
    for e in entries.iter_mut() {
        let count = seen_at_offset.entry(e.offset).or_insert(0);
        if e.submessage_index == 0 && *count > 0 {
            e.submessage_index = *count;
        }
        *count += 1;
    }

    for e in entries.iter_mut() {
        if let Ok(pos) = distinct_offsets.binary_search(&e.offset)
            && pos + 1 < distinct_offsets.len()
        {
            e.length = Some(distinct_offsets[pos + 1] - e.offset);
        }
    }
}

/// Extract Section 4 parameter/level/step/member metadata for sidecar-less GRIB2 scanning.
pub fn parse_section4_entry(
    discipline: u8,
    sec1: Option<&[u8]>,
    sec4: &[u8],
    offset: u64,
    total_length: u64,
    submessage_index: usize,
) -> Result<Grib2FieldEntry, ZarrError> {
    if sec4.len() < 34 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: format!("offset:{offset}"),
            detail: format!("truncated GRIB2 Section 4 ({} < 34 bytes)", sec4.len()),
        });
    }
    let pdt = u16::from_be_bytes([sec4[7], sec4[8]]);
    let cat = sec4[9];
    let num = sec4[10];
    let short_name = lookup_grib2_short_name(discipline, cat, num);
    let time_unit = sec4[17];
    let fcst_val = read_signed_mag_be(&sec4[18..22]);
    let step_hours = convert_grib2_time_to_hours(time_unit, fcst_val);

    let surf1_type = sec4[22];
    let surf1_scale = sec4[23];
    let surf1_val = read_i32_sm_opt(&sec4[24..28]);
    let level_val_scaled = surf1_val.map(|v| {
        let s = if (surf1_scale & 0x80) != 0 {
            -((surf1_scale & 0x7F) as i32)
        } else {
            surf1_scale as i32
        };
        (v as f64) * 10.0_f64.powi(-s)
    });

    let (level_key, level_dim, level_value, level_units) = match surf1_type {
        1 => ("surface".into(), None, None, None),
        100 => (
            "isobaricInhPa".into(),
            Some("isobaricInhPa".into()),
            level_val_scaled.map(|pa| pa / 100.0),
            Some("hPa".into()),
        ),
        101 => ("meanSea".into(), None, None, None),
        103 => {
            let tag = level_val_scaled
                .map(|m| format!("{}m", format_compact_num(m)))
                .unwrap_or_else(|| "heightAboveGround".into());
            (tag, None, level_val_scaled, Some("m".into()))
        }
        105 => (
            "hybrid".into(),
            Some("hybrid".into()),
            level_val_scaled,
            Some("1".into()),
        ),
        200 => ("entireAtmosphere".into(), None, None, None),
        other => (format!("level_{other}"), None, level_val_scaled, None),
    };

    let member = if matches!(pdt, 1 | 11) && sec4.len() >= 36 {
        Some(sec4[35].to_string())
    } else {
        None
    };

    let ref_time = sec1.and_then(|s1| {
        if s1.len() < 19 {
            return None;
        }
        let year = u16::from_be_bytes([s1[12], s1[13]]);
        let month = s1[14];
        let day = s1[15];
        let hour = s1[16];
        let min = s1[17];
        let sec = s1[18];
        Some(format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}"))
    });

    Ok(Grib2FieldEntry {
        offset,
        length: Some(total_length),
        submessage_index,
        short_name,
        level_key,
        level_dim,
        level_value,
        level_units,
        step_hours: Some(step_hours),
        member,
        ref_time,
    })
}

fn convert_grib2_time_to_hours(unit: u8, val: i64) -> f64 {
    let v = val as f64;
    match unit {
        0 => v / 60.0,
        1 => v,
        2 => v * 24.0,
        10 => v * 3.0,
        11 => v * 6.0,
        12 => v * 12.0,
        13 => v / 3600.0,
        _ => v,
    }
}

fn lookup_grib2_short_name(discipline: u8, cat: u8, num: u8) -> String {
    match (discipline, cat, num) {
        (0, 0, 0) => "TMP".into(),
        (0, 0, 4) => "TMAX".into(),
        (0, 0, 5) => "TMIN".into(),
        (0, 0, 6) => "DPT".into(),
        (0, 1, 0) => "SPFH".into(),
        (0, 1, 1) => "RH".into(),
        (0, 1, 8) => "APCP".into(),
        (0, 1, 11) => "SNOD".into(),
        (0, 2, 2) => "UGRD".into(),
        (0, 2, 3) => "VGRD".into(),
        (0, 2, 8) => "VVEL".into(),
        (0, 2, 22) => "GUST".into(),
        (0, 3, 0) => "PRES".into(),
        (0, 3, 1) => "PRMSL".into(),
        (0, 3, 5) => "HGT".into(),
        (0, 6, 1) => "TCDC".into(),
        (0, 16, 196) => "REFC".into(),
        _ => format!("var_d{discipline}_c{cat}_p{num}"),
    }
}

fn sanitize_var_token(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn format_compact_num(v: f64) -> String {
    if (v.fract()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn classify_noaa_level(level: &str) -> (String, Option<String>, Option<f64>, Option<String>) {
    let lower = level.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_suffix(" mb")
        && let Ok(hpa) = rest.trim().parse::<f64>()
    {
        return (
            "isobaricInhPa".into(),
            Some("isobaricInhPa".into()),
            Some(hpa),
            Some("hPa".into()),
        );
    }
    if let Some(rest) = lower.strip_suffix(" m above ground")
        && let Ok(m) = rest.trim().parse::<f64>()
    {
        return (
            format!("{}m", format_compact_num(m)),
            None,
            Some(m),
            Some("m".into()),
        );
    }
    if let Some(rest) = lower.strip_suffix(" hybrid level")
        && let Ok(lvl) = rest.trim().parse::<f64>()
    {
        return (
            "hybrid".into(),
            Some("hybrid".into()),
            Some(lvl),
            Some("1".into()),
        );
    }
    match lower.as_str() {
        "surface" => ("surface".into(), None, None, None),
        "mean sea level" => ("meanSea".into(), None, None, None),
        "entire atmosphere" | "entire atmosphere (considered as a single layer)" => {
            ("entireAtmosphere".into(), None, None, None)
        }
        other => (sanitize_var_token(other), None, None, None),
    }
}

fn classify_ecmwf_level(
    levtype: &str,
    levelist: Option<f64>,
) -> (String, Option<String>, Option<f64>, Option<String>) {
    match levtype.trim().to_ascii_lowercase().as_str() {
        "pl" | "isobaricinhpa" => (
            "isobaricInhPa".into(),
            Some("isobaricInhPa".into()),
            levelist,
            Some("hPa".into()),
        ),
        "ml" | "hybrid" => (
            "hybrid".into(),
            Some("hybrid".into()),
            levelist,
            Some("1".into()),
        ),
        "hl" | "heightaboveground" => {
            let tag = levelist
                .map(|m| format!("{}m", format_compact_num(m)))
                .unwrap_or_else(|| "heightAboveGround".into());
            (tag, None, levelist, Some("m".into()))
        }
        "sfc" | "surface" => ("surface".into(), None, None, None),
        "msl" => ("meanSea".into(), None, None, None),
        other => (sanitize_var_token(other), None, levelist, None),
    }
}

fn parse_noaa_fcst_step(fcst: &str) -> Option<f64> {
    let lower = fcst.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "anl" {
        return Some(0.0);
    }
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    let num_str = tokens[0].rsplit('-').next().unwrap_or(tokens[0]);
    let val = num_str.parse::<f64>().ok()?;
    let unit = tokens.get(1).copied().unwrap_or("hour");
    if unit.starts_with("min") {
        Some(val / 60.0)
    } else if unit.starts_with("day") {
        Some(val * 24.0)
    } else if unit.starts_with("sec") {
        Some(val / 3600.0)
    } else {
        Some(val)
    }
}

fn parse_noaa_member(tok: &str) -> Option<String> {
    let rest = tok
        .strip_prefix("ENS=")
        .or_else(|| tok.strip_prefix("ens="))?;
    let trimmed = rest.trim().trim_start_matches('+');
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_json_step_hours(v: &Value) -> Option<f64> {
    if let Some(n) = v.as_f64() {
        return Some(n);
    }
    if let Some(s) = v.as_str() {
        let last = s.trim().rsplit('-').next().unwrap_or(s.trim());
        return last.parse::<f64>().ok();
    }
    None
}

fn json_num_or_str_f64(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.trim().parse::<f64>().ok())
}

fn json_scalar_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn format_compact_date(raw: &str) -> Option<String> {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 10 {
        let y = &digits[0..4];
        let m = &digits[4..6];
        let d = &digits[6..8];
        let hh = &digits[8..10];
        let mm = if digits.len() >= 12 { &digits[10..12] } else { "00" };
        Some(format!("{y}-{m}-{d}T{hh}:{mm}:00"))
    } else if digits.len() == 8 {
        Some(format!("{}-{}-{}T00:00:00", &digits[0..4], &digits[4..6], &digits[6..8]))
    } else {
        None
    }
}
