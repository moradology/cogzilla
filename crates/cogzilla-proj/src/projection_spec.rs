//! Canonical projection specification IR ([`ProjectionSpec`] + [`ProjectionMethod`]) shared by
//! GeoKeys, EPSG tables, WKT/PROJ4 extension builders, and CF `grid_mapping` resolution.

use crate::crs::CrsModel;
use crate::ellipsoid::{
    AlbersEqualArea, CylindricalEqualArea, Ellipsoid, EqualEarth, Equirectangular, Geostationary,
    HelmertTransform, HotineObliqueMercator, HotineObliqueMercatorParams, Krovak, KrovakParams,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Mollweide, ObliqueStereographic,
    PolarStereographic, RotatedPole, Sinusoidal, SweepAxis, SwissObliqueMercator,
    TransverseMercator,
};

/// Projection method and method-specific parameters for [`ProjectionSpec`].
///
/// All angular parameters are in **degrees**. Linear height (`Geostationary::height_m`) is in
/// **metres**. False easting/northing and output linear unit are carried on [`ProjectionSpec`].
#[derive(Debug, Clone, Copy)]
pub enum ProjectionMethod {
    /// Unprojected geographic longitude/latitude in degrees.
    Geographic,
    /// Rotated pole geographic coordinates (degrees).
    RotatedPole {
        /// Latitude of the rotated north pole in degrees.
        pole_lat_deg: f64,
        /// Longitude of the rotated north pole in degrees.
        pole_lon_deg: f64,
        /// Longitude of the north pole in the rotated grid in degrees.
        north_pole_grid_lon_deg: f64,
    },
    /// Transverse Mercator.
    TransverseMercator {
        /// Latitude of natural origin in degrees.
        lat0_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
        /// Scale factor at central meridian.
        k0: f64,
    },
    /// Lambert Conformal Conic (1 standard parallel).
    Lcc1sp {
        /// Standard parallel / latitude of origin in degrees.
        lat0_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
        /// Scale factor at origin.
        k0: f64,
    },
    /// Lambert Conformal Conic (2 standard parallels).
    Lcc2sp {
        /// First standard parallel in degrees.
        lat1_deg: f64,
        /// Second standard parallel in degrees.
        lat2_deg: f64,
        /// Latitude of false origin in degrees.
        lat0_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Albers Equal Area Conic.
    Albers {
        /// First standard parallel in degrees.
        lat1_deg: f64,
        /// Second standard parallel in degrees.
        lat2_deg: f64,
        /// Latitude of false origin in degrees.
        lat0_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Polar Stereographic parameterized by latitude of true scale (`lat_ts`).
    PolarStandardParallel {
        /// Latitude of true scale in degrees (positive for north pole, negative for south pole).
        lat_ts_deg: f64,
        /// Central meridian / straight vertical longitude from pole in degrees.
        lon0_deg: f64,
    },
    /// Polar Stereographic parameterized by pole hemisphere and scale factor at the pole.
    PolarPoleScale {
        /// `true` for south polar stereographic, `false` for north polar stereographic.
        south: bool,
        /// Scale factor at the pole.
        k0: f64,
        /// Central meridian / straight vertical longitude from pole in degrees.
        lon0_deg: f64,
    },
    /// Lambert Azimuthal Equal Area.
    LambertAzimuthalEqualArea {
        /// Latitude of projection origin in degrees.
        lat0_deg: f64,
        /// Longitude of projection origin in degrees.
        lon0_deg: f64,
    },
    /// Sinusoidal.
    Sinusoidal {
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Cylindrical Equal Area.
    CylindricalEqualArea {
        /// Latitude of true scale (standard parallel) in degrees.
        lat_ts_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Equal Earth.
    EqualEarth {
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Mollweide.
    Mollweide {
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Mercator (1 standard parallel / scale factor at equator).
    Mercator1sp {
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
        /// Scale factor at the equator.
        k0: f64,
    },
    /// Mercator (2 standard parallels / latitude of true scale).
    Mercator2sp {
        /// Latitude of true scale in degrees.
        lat_ts_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Equirectangular / Equidistant Cylindrical.
    Equirectangular {
        /// Latitude of true scale in degrees.
        lat_ts_deg: f64,
        /// Latitude of origin in degrees.
        lat0_deg: f64,
        /// Central meridian longitude in degrees.
        lon0_deg: f64,
    },
    /// Oblique Stereographic.
    ObliqueStereographic {
        /// Latitude of natural origin in degrees.
        lat0_deg: f64,
        /// Longitude of natural origin in degrees.
        lon0_deg: f64,
        /// Scale factor at natural origin.
        k0: f64,
    },
    /// Swiss Oblique Mercator (SOMERC).
    SwissObliqueMercator {
        /// Latitude of projection center in degrees.
        lat0_deg: f64,
        /// Longitude of projection center in degrees.
        lon0_deg: f64,
    },
    /// Geostationary satellite view.
    Geostationary {
        /// Perspective point height above the ellipsoid equator in **metres**.
        height_m: f64,
        /// Sub-satellite longitude in degrees.
        lon0_deg: f64,
        /// Scan sweep angle axis (`SweepAxis::X` or `SweepAxis::Y`).
        sweep: SweepAxis,
    },
    /// Hotine Oblique Mercator.
    HotineObliqueMercator {
        /// Latitude of projection center in degrees.
        lat0_deg: f64,
        /// Longitude of projection center in degrees.
        lonc_deg: f64,
        /// Azimuth of the initial/central line in degrees.
        alpha_deg: f64,
        /// Rectified grid angle in degrees.
        gamma_deg: f64,
        /// Scale factor on the initial line.
        k0: f64,
        /// `true` for Variant A (`no_uoff`), `false` for Variant B.
        no_uoff: bool,
    },
    /// Krovak (Czech/Slovak S-JTSK).
    Krovak {
        /// Latitude of projection center in degrees.
        lat0_deg: f64,
        /// Longitude of projection center in degrees.
        lon0_deg: f64,
        /// Azimuth of the central line in degrees.
        azimuth_deg: f64,
        /// Pseudo standard parallel 1 in degrees.
        pseudo_std_parallel_deg: f64,
        /// Scale factor on the pseudo standard parallel.
        k0: f64,
        /// `true` for East-North (`EPSG:5514`), `false` for South-West (`EPSG:5513`).
        east_north: bool,
    },
}

/// Canonical specification for building a [`CrsModel`] from structured projection parameters.
///
/// `false_easting` and `false_northing` are expressed in the **output CRS linear units**
/// (`metres_per_unit` metres per coordinate unit). For angular methods (`Geographic`,
/// `RotatedPole`), `metres_per_unit`, `false_easting`, and `false_northing` are ignored.
#[derive(Debug, Clone, Copy)]
pub struct ProjectionSpec {
    /// Projection method and method-specific parameters.
    pub method: ProjectionMethod,
    /// Reference ellipsoid (semi-major axis in metres and flattening).
    pub ellipsoid: Ellipsoid,
    /// Output coordinate linear unit in metres per CRS unit (e.g. `1.0` for metres, `1000.0` for
    /// kilometres, or `height_m` for geostationary scan radians).
    pub metres_per_unit: f64,
    /// False easting in output CRS units.
    pub false_easting: f64,
    /// False northing in output CRS units.
    pub false_northing: f64,
}

impl ProjectionSpec {
    /// Build the unshifted base [`CrsModel`] directly from the projection method without canonical
    /// Mercator promotion (`Epsg3857` / `WorldMercator`). Used by packed EPSG/GeoKey/WKT/PROJ
    /// internal adapters that require exact variant preservation.
    pub(crate) fn build_base(&self) -> CrsModel {
        let ellip = self.ellipsoid;
        let unit = self.metres_per_unit;
        let fe = self.false_easting;
        let fn_ = self.false_northing;

        match self.method {
            ProjectionMethod::Geographic => CrsModel::Geographic,
            ProjectionMethod::RotatedPole {
                pole_lat_deg,
                pole_lon_deg,
                north_pole_grid_lon_deg,
            } => CrsModel::RotatedPole(RotatedPole::new(
                pole_lat_deg,
                pole_lon_deg,
                north_pole_grid_lon_deg,
            )),
            ProjectionMethod::TransverseMercator { lat0_deg, lon0_deg, k0 } => {
                let mut m = TransverseMercator::new(ellip, lon0_deg, lat0_deg, k0, fe, fn_);
                m.unit = unit;
                CrsModel::TransverseMercator(m)
            }
            ProjectionMethod::Lcc1sp { lat0_deg, lon0_deg, k0 } => {
                let mut m = LambertConformalConic::new_1sp(ellip, lat0_deg, lon0_deg, k0, fe, fn_);
                m.unit = unit;
                CrsModel::LambertConformalConic(m)
            }
            ProjectionMethod::Lcc2sp {
                lat1_deg,
                lat2_deg,
                lat0_deg,
                lon0_deg,
            } => {
                let mut m = LambertConformalConic::new_2sp(
                    ellip, lat1_deg, lat2_deg, lat0_deg, lon0_deg, fe, fn_,
                );
                m.unit = unit;
                CrsModel::LambertConformalConic(m)
            }
            ProjectionMethod::Albers {
                lat1_deg,
                lat2_deg,
                lat0_deg,
                lon0_deg,
            } => {
                let mut m =
                    AlbersEqualArea::new(ellip, lat1_deg, lat2_deg, lat0_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::Albers(m)
            }
            ProjectionMethod::PolarStandardParallel { lat_ts_deg, lon0_deg } => {
                let mut m = PolarStereographic::new(ellip, lat_ts_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::PolarStereographic(m)
            }
            ProjectionMethod::PolarPoleScale { south, k0, lon0_deg } => {
                let mut m =
                    PolarStereographic::new_pole_scale(ellip, south, k0, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::PolarStereographic(m)
            }
            ProjectionMethod::LambertAzimuthalEqualArea { lat0_deg, lon0_deg } => {
                let mut m = LambertAzimuthalEqualArea::new(ellip, lat0_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::Laea(m)
            }
            ProjectionMethod::Sinusoidal { lon0_deg } => {
                let mut m = Sinusoidal::new(ellip, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::Sinusoidal(m)
            }
            ProjectionMethod::CylindricalEqualArea { lat_ts_deg, lon0_deg } => {
                let mut m = CylindricalEqualArea::new(ellip, lat_ts_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::CylindricalEqualArea(m)
            }
            ProjectionMethod::EqualEarth { lon0_deg } => {
                let mut m = EqualEarth::new(ellip, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::EqualEarth(m)
            }
            ProjectionMethod::Mollweide { lon0_deg } => {
                let mut m = Mollweide::new(ellip, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::Mollweide(m)
            }
            ProjectionMethod::Mercator1sp { lon0_deg, k0 } => {
                let mut m = Mercator::new_1sp(ellip, lon0_deg, k0, fe, fn_);
                m.unit = unit;
                CrsModel::Mercator(m)
            }
            ProjectionMethod::Mercator2sp { lat_ts_deg, lon0_deg } => {
                let mut m = Mercator::new_2sp(ellip, lat_ts_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::Mercator(m)
            }
            ProjectionMethod::Equirectangular {
                lat_ts_deg,
                lat0_deg,
                lon0_deg,
            } => {
                let mut m = Equirectangular::new(ellip, lat_ts_deg, lat0_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::Equirectangular(m)
            }
            ProjectionMethod::ObliqueStereographic { lat0_deg, lon0_deg, k0 } => {
                let mut m = ObliqueStereographic::new(ellip, lat0_deg, lon0_deg, k0, fe, fn_);
                m.unit = unit;
                CrsModel::ObliqueStereographic(m)
            }
            ProjectionMethod::SwissObliqueMercator { lat0_deg, lon0_deg } => {
                let mut m = SwissObliqueMercator::new(ellip, lat0_deg, lon0_deg, fe, fn_);
                m.unit = unit;
                CrsModel::SwissObliqueMercator(m)
            }
            ProjectionMethod::Geostationary {
                height_m,
                lon0_deg,
                sweep,
            } => {
                let mut m = Geostationary::new(ellip, height_m, lon0_deg, sweep, fe, fn_);
                m.unit = unit;
                CrsModel::Geostationary(m)
            }
            ProjectionMethod::HotineObliqueMercator {
                lat0_deg,
                lonc_deg,
                alpha_deg,
                gamma_deg,
                k0,
                no_uoff,
            } => {
                let mut m = HotineObliqueMercator::new(HotineObliqueMercatorParams {
                    ellip,
                    lat0_deg,
                    lonc_deg,
                    alpha_deg,
                    gamma_deg,
                    k0,
                    false_easting: fe,
                    false_northing: fn_,
                    no_uoff,
                });
                m.unit = unit;
                CrsModel::HotineObliqueMercator(m)
            }
            ProjectionMethod::Krovak {
                lat0_deg,
                lon0_deg,
                azimuth_deg,
                pseudo_std_parallel_deg,
                k0,
                east_north,
            } => {
                let mut m = Krovak::new(KrovakParams {
                    ellip,
                    lat0_deg,
                    lon0_deg,
                    azimuth_deg,
                    pseudo_std_parallel_deg,
                    k0,
                    false_easting: fe,
                    false_northing: fn_,
                    east_north,
                });
                m.unit = unit;
                CrsModel::Krovak(m)
            }
        }
    }

    /// Build a [`CrsModel`] from this specification and an optional Helmert datum shift.
    ///
    /// Canonical unshifted Mercator specifications with zero central meridian, unit scale, zero
    /// false offsets, and metre units are promoted to [`CrsModel::Epsg3857`] (WGS84 sphere) or
    /// [`CrsModel::WorldMercator`] (WGS84 ellipsoid) fast paths.
    pub fn build(self, shift: Option<HelmertTransform>) -> CrsModel {
        let base_model = match self.method {
            ProjectionMethod::Mercator1sp { lon0_deg, k0 }
                if shift.is_none()
                    && lon0_deg.abs() < 1e-9
                    && (k0 - 1.0).abs() < 1e-9
                    && self.false_easting.abs() < 1e-6
                    && self.false_northing.abs() < 1e-6
                    && (self.metres_per_unit - 1.0).abs() < 1e-9 =>
            {
                promote_canonical_mercator(self.ellipsoid).unwrap_or_else(|| self.build_base())
            }
            ProjectionMethod::Mercator2sp { lat_ts_deg, lon0_deg }
                if shift.is_none()
                    && lon0_deg.abs() < 1e-9
                    && lat_ts_deg.abs() < 1e-9
                    && self.false_easting.abs() < 1e-6
                    && self.false_northing.abs() < 1e-6
                    && (self.metres_per_unit - 1.0).abs() < 1e-9 =>
            {
                promote_canonical_mercator(self.ellipsoid).unwrap_or_else(|| self.build_base())
            }
            _ => self.build_base(),
        };

        match shift {
            Some(helmert) => CrsModel::DatumShifted {
                inner: Box::new(base_model),
                helmert,
            },
            None => base_model,
        }
    }
}

fn promote_canonical_mercator(ellip: Ellipsoid) -> Option<CrsModel> {
    let is_wgs84_a = (ellip.a - Ellipsoid::WGS84.a).abs() < 1e-3;
    let is_wgs84_ellip = is_wgs84_a && (ellip.f - Ellipsoid::WGS84.f).abs() < 1e-9;
    let is_3857_sphere = is_wgs84_a && ellip.f == 0.0;
    if is_3857_sphere {
        Some(CrsModel::Epsg3857)
    } else if is_wgs84_ellip {
        Some(CrsModel::WorldMercator)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_mercator_promotion_vs_build_base() {
        let sphere_spec = ProjectionSpec {
            method: ProjectionMethod::Mercator1sp {
                lon0_deg: 0.0,
                k0: 1.0,
            },
            ellipsoid: Ellipsoid::sphere(Ellipsoid::WGS84.a),
            metres_per_unit: 1.0,
            false_easting: 0.0,
            false_northing: 0.0,
        };
        assert!(matches!(sphere_spec.build_base(), CrsModel::Mercator(_)));
        assert!(matches!(sphere_spec.build(None), CrsModel::Epsg3857));

        let ellip_spec = ProjectionSpec {
            method: ProjectionMethod::Mercator2sp {
                lat_ts_deg: 0.0,
                lon0_deg: 0.0,
            },
            ellipsoid: Ellipsoid::WGS84,
            metres_per_unit: 1.0,
            false_easting: 0.0,
            false_northing: 0.0,
        };
        assert!(matches!(ellip_spec.build_base(), CrsModel::Mercator(_)));
        assert!(matches!(ellip_spec.build(None), CrsModel::WorldMercator));

        // Non-metre unit or datum shift must NOT promote to Epsg3857/WorldMercator.
        let km_spec = ProjectionSpec {
            metres_per_unit: 1000.0,
            ..ellip_spec
        };
        assert!(matches!(km_spec.build(None), CrsModel::Mercator(m) if (m.unit - 1000.0).abs() < 1e-9));
        let shifted = ellip_spec.build(Some(HelmertTransform::NAD27_TO_WGS84));
        assert!(matches!(
            shifted,
            CrsModel::DatumShifted { inner, .. } if matches!(*inner, CrsModel::Mercator(_))
        ));
    }

    #[test]
    fn nonzero_offsets_preserved_in_km_and_geos_radians() {
        let tm_km = ProjectionSpec {
            method: ProjectionMethod::TransverseMercator {
                lat0_deg: 0.0,
                lon0_deg: -123.0,
                k0: 0.9996,
            },
            ellipsoid: Ellipsoid::WGS84,
            metres_per_unit: 1000.0,
            false_easting: 500.0,
            false_northing: 0.0,
        }
        .build(None);
        let (x, y) = tm_km.from_lonlat_deg(-123.0, 0.0);
        assert!((x - 500.0).abs() < 1e-9);
        assert!(y.abs() < 1e-9);

        let h = 35_786_023.0;
        let geos_rad = ProjectionSpec {
            method: ProjectionMethod::Geostationary {
                height_m: h,
                lon0_deg: -75.0,
                sweep: SweepAxis::X,
            },
            ellipsoid: Ellipsoid::WGS84,
            metres_per_unit: h,
            false_easting: 0.01,
            false_northing: -0.02,
        }
        .build(None);
        let (gx, gy) = geos_rad.from_lonlat_deg(-75.0, 0.0);
        assert!((gx - 0.01).abs() < 1e-9);
        assert!((gy - (-0.02)).abs() < 1e-9);
    }
}
