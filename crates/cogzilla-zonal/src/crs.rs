//! `CrsModel` adapters over the CRS-free `exactcover` engine.
//!
//! `exactcover` works in pixel / grid space and takes plain closures for coordinate mappings.
//! This module binds those closures to [`CrsModel`] (and optional GCP warps) so callers can keep
//! passing a CRS: legacy GeoJSON `"crs"` extraction, [`PolygonMask`] CRS constructors, pixel-area
//! models, mask projection, cross-CRS vector burning, and exact-grid statistics.

use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, GcpPoly};
use exactcover::{
    BurnGrid, BurnMode, BurnedLabels, ExactGridSpec, PixelAreaModel, PolygonMask,
    ProjectedMaskWindow, ZoneFeature, ZoneGeometry,
};

use crate::band_stats::StatsOptions;
use crate::error::ZonalError;

pub use cogzilla_proj::parse_coord_crs_with_epsg;

/// Convert a Cogzilla [`Affine2D`] into the `exactcover` copy of the same six coefficients.
#[inline]
pub fn ec_affine(a: &Affine2D) -> exactcover::Affine2D {
    exactcover::Affine2D { a: a.a, b: a.b, c: a.c, d: a.d, e: a.e, f: a.f }
}

/// Longitude period (in pixels) of a geographic grid; see [`exactcover::lon_period_px`].
#[inline]
pub fn lon_period_px(pixel_to_crs: &Affine2D, is_geographic: bool) -> Option<f64> {
    exactcover::lon_period_px(&ec_affine(pixel_to_crs), is_geographic)
}

/// Borrowed georeferencing view of a raster grid: size, affine, and optional GCP warp.
#[derive(Debug, Clone, Copy)]
pub struct GridDesc<'a> {
    pub width: u32,
    pub height: u32,
    pub pixel_to_crs: Affine2D,
    pub gcp_poly: Option<&'a GcpPoly>,
}

/// Extract a legacy GeoJSON 2008 `"crs"` member (e.g.
/// `{"type": "name", "properties": {"name": "EPSG:32610"}}` or
/// `{"type": "EPSG", "properties": {"code": 32610}}`) from a GeoJSON object.
///
/// Checks `val["crs"]`, and if `val` is a `Feature` without its own `"crs"`, also checks
/// `val["geometry"]["crs"]`. Returns `Ok(None)` when absent or `null`.
pub fn extract_geojson_crs(val: &serde_json::Value) -> Result<Option<CrsModel>, ZonalError> {
    let crs_val = val.get("crs").filter(|v| !v.is_null()).or_else(|| {
        if val.get("type").and_then(|v| v.as_str()) == Some("Feature") {
            val.get("geometry").and_then(|g| g.get("crs")).filter(|v| !v.is_null())
        } else {
            None
        }
    });
    let Some(crs_obj) = crs_val else {
        return Ok(None);
    };
    let parse = |s: &str| {
        parse_coord_crs_with_epsg(s)
            .map(|(model, _)| Some(model))
            .map_err(|e| ZonalError::BadRequest(format!("invalid GeoJSON crs: {e}")))
    };
    if let Some(s) = crs_obj.as_str() {
        return parse(s);
    }
    let crs_type =
        crs_obj.get("type").and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
    let props = crs_obj.get("properties");
    if crs_type == "name" {
        let name = props.and_then(|p| p.get("name")).and_then(|v| v.as_str()).ok_or_else(|| {
            ZonalError::BadRequest(
                "invalid GeoJSON crs: type 'name' requires properties.name string".into(),
            )
        })?;
        return parse(name);
    }
    if crs_type == "epsg" {
        let code_val = props.and_then(|p| p.get("code"));
        let raw = if let Some(n) = code_val.and_then(|v| v.as_u64()) {
            format!("EPSG:{n}")
        } else if let Some(s) = code_val.and_then(|v| v.as_str()) {
            if s.to_ascii_lowercase().starts_with("epsg:") {
                s.to_string()
            } else {
                format!("EPSG:{s}")
            }
        } else {
            return Err(ZonalError::BadRequest(
                "invalid GeoJSON crs: type 'EPSG' requires properties.code".into(),
            ));
        };
        return parse(&raw);
    }
    Err(ZonalError::BadRequest(
        "unsupported GeoJSON crs member (expected type 'name' or 'EPSG'; specify coord_crs)"
            .to_string(),
    ))
}

/// Transform a WGS84 `(lon, lat)` degree coordinate into the dataset CRS while preserving
/// `lon_shift_deg` across datum-shifted geographic CRSs (e.g. NAD27/OSGB36/Amersfoort/CH1903).
#[inline]
pub fn lonlat_to_dataset_crs(
    crs: &CrsModel,
    is_geo_dataset: bool,
    is_wgs84_geo: bool,
    lon_shift_deg: f64,
    lon: f64,
    lat: f64,
) -> (f64, f64) {
    if is_wgs84_geo {
        (lon + lon_shift_deg, lat)
    } else if is_geo_dataset {
        let (gx, gy) = crs.from_lonlat_deg(lon, lat);
        (gx + lon_shift_deg, gy)
    } else {
        crs.from_lonlat_deg(lon + lon_shift_deg, lat)
    }
}

/// [`PolygonMask`] constructors and projections that take a [`CrsModel`].
pub trait PolygonMaskCrsExt: Sized {
    /// Parse GeoJSON whose coordinates are in `coord_crs` (or, when `None`, in the object's own
    /// legacy `"crs"` member, falling back to WGS84 degrees).
    fn from_geojson_in_crs(
        val: &serde_json::Value,
        coord_crs: Option<&CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError>;

    /// Build a mask directly from a cloud-native [`ZoneGeometry`] without a JSON round-trip.
    fn from_zone_geometry_in_crs(
        geom: &ZoneGeometry,
        effective_crs: Option<&CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError>;

    /// Exact tight bounding box of this feature's vertices directly in `dst_crs` (avoiding the
    /// area expansion caused by reprojecting an axis-aligned WGS84 envelope).
    fn bbox_in_crs(&self, dst_crs: &CrsModel) -> Option<[f64; 4]>;

    /// Rasterize onto a `(w, h)` grid covering `bbox` in `dst_crs` with GDAL `ALL_TOUCHED=TRUE`
    /// semantics.
    fn rasterize_all_touched_in_crs(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &CrsModel,
    ) -> Vec<bool>;

    /// [`Self::rasterize_all_touched_in_crs`] packed into a compact 1-bit-per-pixel `Vec<u32>`
    /// mask (LSB-first within each word); returns `(mask_bits, covered_pixel_count)`.
    fn rasterize_all_touched_bits_in_crs(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &CrsModel,
    ) -> (Vec<u32>, usize);
}

fn finish_crs_mask(
    built: Result<(PolygonMask, [f64; 4]), ZonalError>,
    crs: Option<&CrsModel>,
) -> Result<(PolygonMask, [f64; 4]), ZonalError> {
    built.map(|(mut mask, bbox)| {
        mask.coord_crs_projected = crs.is_some_and(|c| !c.is_geographic());
        (mask, bbox)
    })
}

impl PolygonMaskCrsExt for PolygonMask {
    fn from_geojson_in_crs(
        val: &serde_json::Value,
        coord_crs: Option<&CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let owned_geojson_crs = if coord_crs.is_none() { extract_geojson_crs(val)? } else { None };
        let effective = coord_crs.or(owned_geojson_crs.as_ref());
        let built = match effective {
            Some(crs) => {
                Self::from_geojson_with(val, |x, y| Some(crs.to_lonlat_deg(x, y)))
            }
            None => Self::from_geojson(val),
        };
        finish_crs_mask(built, effective)
    }

    fn from_zone_geometry_in_crs(
        geom: &ZoneGeometry,
        effective_crs: Option<&CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let built = match effective_crs {
            Some(crs) => {
                Self::from_zone_geometry_with(geom, |x, y| Some(crs.to_lonlat_deg(x, y)))
            }
            None => Self::from_zone_geometry(geom),
        };
        finish_crs_mask(built, effective_crs)
    }

    fn bbox_in_crs(&self, dst_crs: &CrsModel) -> Option<[f64; 4]> {
        self.bbox_in_grid(|lon, lat| Some(dst_crs.from_lonlat_deg(lon, lat)))
    }

    fn rasterize_all_touched_in_crs(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &CrsModel,
    ) -> Vec<bool> {
        if dst_crs.is_wgs84_degrees() {
            self.rasterize_all_touched(w, h, bbox, true)
        } else {
            self.rasterize_all_touched_with(w, h, bbox, dst_crs.is_geographic(), |lon, lat| {
                Some(dst_crs.from_lonlat_deg(lon, lat))
            })
        }
    }

    fn rasterize_all_touched_bits_in_crs(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &CrsModel,
    ) -> (Vec<u32>, usize) {
        let bools = self.rasterize_all_touched_in_crs(w, h, bbox, dst_crs);
        let mut words = vec![0u32; bools.len().div_ceil(32)];
        let mut covered = 0usize;
        for (i, &on) in bools.iter().enumerate() {
            if on {
                words[i / 32] |= 1 << (i % 32);
                covered += 1;
            }
        }
        (words, covered)
    }
}

/// [`PixelAreaModel`] construction for a [`CrsModel`].
pub trait PixelAreaModelCrsExt {
    /// Pick the cheapest exact per-pixel WGS84 ellipsoidal area model for `crs` over the window
    /// `[c0 .. c0 + win_w) × [r0 .. r0 + win_h)`: closed-form for axis-aligned geographic and Web
    /// Mercator grids and for ellipsoidal equal-area projections, otherwise a Jacobian lattice.
    fn build(
        crs: &CrsModel,
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
    ) -> PixelAreaModel;
}

impl PixelAreaModelCrsExt for PixelAreaModel {
    fn build(
        crs: &CrsModel,
        p2c: &Affine2D,
        c0: usize,
        r0: usize,
        win_w: usize,
        win_h: usize,
    ) -> PixelAreaModel {
        if win_w == 0 || win_h == 0 {
            return PixelAreaModel::Constant(0.0);
        }
        let ec_p2c = ec_affine(p2c);
        if p2c.is_axis_aligned() {
            if crs.is_geographic() {
                return PixelAreaModel::axis_aligned(&ec_p2c, c0, r0, win_w, win_h, |x| x, |y| y);
            }
            if crs.is_web_mercator() {
                return PixelAreaModel::axis_aligned(
                    &ec_p2c,
                    c0,
                    r0,
                    win_w,
                    win_h,
                    |x| cogzilla_proj::mercator_to_lonlat_deg(x, 0.0).0,
                    |y| cogzilla_proj::mercator_to_lonlat_deg(0.0, y).1,
                );
            }
        }
        // Every pixel of an ellipsoidal equal-area projection has the same ground area.
        let equal_area_ellipsoidal = match crs {
            CrsModel::Albers(p) => p.e2 > 0.0,
            CrsModel::Laea(p) => p.e2 > 0.0,
            CrsModel::CylindricalEqualArea(p) => p.e2 > 0.0,
            CrsModel::EqualEarth(p) => p.e2 > 0.0,
            CrsModel::Sinusoidal(p) => p.e2 > 0.0,
            _ => false,
        };
        if equal_area_ellipsoidal {
            return PixelAreaModel::equal_area(&ec_p2c, crs.linear_unit_metres());
        }
        PixelAreaModel::from_mapping(&ec_p2c, c0, r0, win_w, win_h, |x, y| crs.to_lonlat_deg(x, y))
    }
}

/// Per-cell WGS84 geodesic segment lengths (metres) of `lines_px` on an affine grid in `crs`; see
/// [`exactcover::rasterize_line_geodesic_lengths_m_with`].
pub fn rasterize_line_geodesic_lengths_m(
    lines_px: &[Vec<(f64, f64)>],
    crs: &CrsModel,
    p2c: &Affine2D,
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
) -> Result<Vec<f64>, ZonalError> {
    exactcover::rasterize_line_geodesic_lengths_m_with(lines_px, c0, r0, win_w, win_h, |px, py| {
        let (sx, sy) = p2c.forward(px, py);
        crs.to_lonlat_deg(sx, sy)
    })
}

/// Project a [`PolygonMask`] (WGS84 lon/lat) onto `grid`'s pixel grid in `crs` and return the
/// clamped `[c0, c1) × [r0, r1)` pixel window.
///
/// `densify_lonlat` and `total_verts` are accepted for source compatibility: `exactcover`
/// subdivides every projected edge adaptively against a pixel-space chord-error tolerance.
pub fn project_mask_to_grid(
    pm: &PolygonMask,
    crs: &CrsModel,
    grid: &GridDesc<'_>,
    is_geo: bool,
    _densify_lonlat: bool,
    _total_verts: usize,
) -> Result<ProjectedMaskWindow, ZonalError> {
    match grid.gcp_poly {
        None => {
            let ec_grid = exactcover::GridDesc {
                width: grid.width,
                height: grid.height,
                pixel_to_crs: ec_affine(&grid.pixel_to_crs),
            };
            let is_wgs84_geo = crs.is_wgs84_degrees();
            exactcover::project_mask_to_grid_with(pm, &ec_grid, is_geo, |lon, lat| {
                Some(lonlat_to_dataset_crs(crs, is_geo, is_wgs84_geo, 0.0, lon, lat))
            })
        }
        Some(poly) => {
            // A GCP warp maps CRS coordinates straight to pixels: project through an identity
            // pixel-space grid.
            let identity = exactcover::GridDesc {
                width: grid.width,
                height: grid.height,
                pixel_to_crs: exactcover::Affine2D {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 0.0,
                    e: 1.0,
                    f: 0.0,
                },
            };
            exactcover::project_mask_to_grid_with(pm, &identity, false, |lon, lat| {
                let (sx, sy) = crs.from_lonlat_deg(lon, lat);
                Some(cogzilla_proj::gcp_crs_to_pixel(poly, sx, sy))
            })
        }
    }
}

/// Densify a ring in WGS84 `(lon, lat)` into pixel space; see
/// [`exactcover::densify_ring_lonlat_with`].
#[derive(Debug, Clone, Copy)]
pub struct RingToPixelOpts<'a> {
    pub crs: &'a CrsModel,
    pub crs_to_pixel: &'a Affine2D,
    pub gcp_poly: Option<&'a GcpPoly>,
    pub is_geo_dataset: bool,
    pub densify_lonlat: bool,
    pub lon_shift_deg: f64,
    pub total_vertices_hint: usize,
}

/// Densify a ring in WGS84 `(lon, lat)` degrees before transforming into a non-geographic
/// dataset CRS, so straight GeoJSON edges do not introduce boundary projection error.
pub fn densify_ring_lonlat_to_pixel(
    ring: &[(f64, f64)],
    opts: &RingToPixelOpts<'_>,
) -> Vec<(f64, f64)> {
    let &RingToPixelOpts {
        crs,
        crs_to_pixel,
        gcp_poly,
        is_geo_dataset,
        densify_lonlat,
        lon_shift_deg,
        total_vertices_hint,
    } = opts;
    let is_wgs84_geo = crs.is_wgs84_degrees();
    exactcover::densify_ring_lonlat_with(ring, densify_lonlat, total_vertices_hint, |lon, lat| {
        let (sx, sy) =
            lonlat_to_dataset_crs(crs, is_geo_dataset, is_wgs84_geo, lon_shift_deg, lon, lat);
        Some(if let Some(poly) = gcp_poly {
            cogzilla_proj::gcp_crs_to_pixel(poly, sx, sy)
        } else {
            crs_to_pixel.forward(sx, sy)
        })
    })
}

fn same_crs(a: &CrsModel, b: &CrsModel) -> bool {
    std::ptr::eq(a, b)
        || (std::mem::discriminant(a) == std::mem::discriminant(b)
            && format!("{a:?}") == format!("{b:?}"))
}

fn burn_grid(target_crs: &CrsModel, affine: &Affine2D, width: u32, height: u32) -> BurnGrid {
    BurnGrid {
        affine: ec_affine(affine),
        width,
        height,
        geographic: target_crs.is_geographic(),
    }
}

/// Source → target coordinate mapping (`source_crs → lon/lat → target_crs`).
fn source_to_target<'a>(
    source_crs: &'a CrsModel,
    target_crs: &'a CrsModel,
) -> impl Fn(f64, f64) -> Option<(f64, f64)> + 'a {
    move |x, y| {
        let (lon, lat) = source_crs.to_lonlat_deg(x, y);
        Some(target_crs.from_lonlat_deg(lon, lat))
    }
}

/// Burn a slice of [`ZoneFeature`] geometries (in `source_crs`) onto a target raster grid
/// `(target_crs, target_affine, width, height)`.
pub fn burn_zones_to_grid(
    target_crs: &CrsModel,
    target_affine: Affine2D,
    width: u32,
    height: u32,
    features: &[ZoneFeature],
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, ZonalError> {
    let grid = burn_grid(target_crs, &target_affine, width, height);
    if same_crs(source_crs, target_crs) {
        exactcover::burn_zones_to_grid(&grid, features, mode)
    } else {
        exactcover::burn_zones_to_grid_with(
            &grid,
            features,
            mode,
            source_to_target(source_crs, target_crs),
        )
    }
}

/// Streaming variant of [`burn_zones_to_grid`] accepting GeoParquet / FlatGeobuf feature
/// iterators without materializing `&[ZoneFeature]`.
pub fn burn_zone_iter_to_grid(
    target_crs: &CrsModel,
    target_affine: Affine2D,
    width: u32,
    height: u32,
    features: impl IntoIterator<Item = Result<ZoneFeature, ZonalError>>,
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, ZonalError> {
    let grid = burn_grid(target_crs, &target_affine, width, height);
    if same_crs(source_crs, target_crs) {
        exactcover::burn_zone_iter_to_grid(&grid, features, mode)
    } else {
        exactcover::burn_zone_iter_to_grid_with(
            &grid,
            features,
            mode,
            source_to_target(source_crs, target_crs),
        )
    }
}

fn exact_grid_spec(
    grid_bbox: [f64; 4],
    grid_crs: &CrsModel,
    win_w: usize,
    win_h: usize,
) -> ExactGridSpec {
    ExactGridSpec { bbox: grid_bbox, win_w, win_h, geographic: grid_crs.is_geographic() }
}

macro_rules! exact_grid_in_crs {
    ($name:ident, $plain:ident, $with:ident, $t:ty) => {
        /// Exact coverage-weighted & ellipsoidal-area-weighted zonal statistics over band planes
        /// on a grid in `grid_crs` covering `grid_bbox`, preserving metric pixels for cross-UTM /
        /// shifted-origin evaluation without degree distortion.
        pub fn $name(
            planes: &[(&str, &str, &[$t])],
            grid_bbox: [f64; 4],
            grid_crs: &CrsModel,
            win_w: usize,
            win_h: usize,
            pm: &PolygonMask,
            opts: &StatsOptions,
        ) -> Result<serde_json::Value, ZonalError> {
            let core = opts.core();
            if grid_crs.is_wgs84_degrees() {
                return exactcover::$plain(planes, grid_bbox, win_w, win_h, pm, &core);
            }
            exactcover::$with(
                planes,
                exact_grid_spec(grid_bbox, grid_crs, win_w, win_h),
                pm,
                &core,
                |lon, lat| Some(grid_crs.from_lonlat_deg(lon, lat)),
                |x, y| grid_crs.to_lonlat_deg(x, y),
            )
        }
    };
}

exact_grid_in_crs!(
    compute_exact_grid_polygon_stats_in_crs,
    compute_exact_grid_polygon_stats,
    compute_exact_grid_polygon_stats_with,
    f32
);
exact_grid_in_crs!(
    compute_exact_grid_polygon_stats_in_crs_f64,
    compute_exact_grid_polygon_stats_f64,
    compute_exact_grid_polygon_stats_with_f64,
    f64
);

/// [`exactcover::compute_exact_grid_polygon_stats`] taking Cogzilla [`StatsOptions`].
pub fn compute_exact_grid_polygon_stats(
    planes: &[(&str, &str, &[f32])],
    wgs_bbox: [f64; 4],
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    exactcover::compute_exact_grid_polygon_stats(planes, wgs_bbox, win_w, win_h, pm, &opts.core())
}

/// `f64` twin of [`compute_exact_grid_polygon_stats`].
pub fn compute_exact_grid_polygon_stats_f64(
    planes: &[(&str, &str, &[f64])],
    wgs_bbox: [f64; 4],
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    exactcover::compute_exact_grid_polygon_stats_f64(
        planes,
        wgs_bbox,
        win_w,
        win_h,
        pm,
        &opts.core(),
    )
}

/// Serialize a [`ZoneGeometry`] directly to RFC 7946 GeoJSON (reprojected to WGS84 when
/// `effective_crs` is `Some`).
pub fn zone_geometry_to_geojson(
    geom: &ZoneGeometry,
    effective_crs: Option<&CrsModel>,
) -> serde_json::Value {
    match effective_crs {
        Some(crs) => exactcover::zone_geometry_to_geojson_with(geom, |x, y| crs.to_lonlat_deg(x, y)),
        None => exactcover::zone_geometry_to_geojson(geom),
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod burn_tests;
#[cfg(test)]
mod coverage_tests;
#[cfg(test)]
mod reducers_tests;
