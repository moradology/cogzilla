//! `CrsModel` adapters over the CRS-free `exactcover` engine.
//!
//! `exactcover` works on a [`Grid`] and takes plain closures for coordinate mappings. This module
//! binds those closures to [`CrsModel`] (and optional GCP warps) so callers can keep passing a
//! CRS: legacy GeoJSON `"crs"` extraction, [`PolygonMask`] CRS constructors, per-cell ground
//! areas, mask projection, prepared zonal geometry ([`ZonalGeom`]), cross-CRS vector burning,
//! and exact-grid statistics.

use std::cell::Cell;
use std::collections::HashMap;
use std::num::NonZeroUsize;

use cogzilla_proj::{CrsModel, Projection};
use cogzilla_raster::{Affine2D, GcpPoly};
use exactcover::{
    AreaWeights, CellAreas, Coverage, CoveredAreas, GeomKind, Grid, GridKind, ProjectedMask,
    Window, ZonalWeights, ZoneGeometry,
};

use crate::band_stats::{BandStats, StatsFlavor, StatsOptions};
use crate::error::ZonalError;
use crate::zone_types::ZoneFeature;

pub use exactcover::BurnMerge;

/// Convert a Cogzilla [`Affine2D`] into the `exactcover` copy of the same six coefficients.
#[inline]
pub fn ec_affine(a: &Affine2D) -> exactcover::Affine2D {
    exactcover::Affine2D {
        a: a.a,
        b: a.b,
        c: a.c,
        d: a.d,
        e: a.e,
        f: a.f,
    }
}

/// Longitude period (in pixels) of a geographic grid whose columns map linearly to longitude.
#[inline]
pub fn lon_period_px(pixel_to_crs: &Affine2D, is_geographic: bool) -> Option<f64> {
    let t = pixel_to_crs;
    (is_geographic && t.b == 0.0 && t.d == 0.0 && t.a != 0.0).then(|| 360.0 / t.a.abs())
}

/// The engine [`Grid`] of a `width × height` raster with `pixel_to_crs`, geographic (antimeridian
/// aware) when `geographic`.
pub fn ec_grid(
    pixel_to_crs: &Affine2D,
    width: u32,
    height: u32,
    geographic: bool,
) -> Result<Grid, ZonalError> {
    let kind = if geographic {
        GridKind::Geographic
    } else {
        GridKind::Planar
    };
    Grid::new(ec_affine(pixel_to_crs), width, height, kind)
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
            val.get("geometry")
                .and_then(|g| g.get("crs"))
                .filter(|v| !v.is_null())
        } else {
            None
        }
    });
    let Some(crs_obj) = crs_val else {
        return Ok(None);
    };
    let parse = |s: &str| {
        CrsModel::from_user_str(s)
            .map(Some)
            .map_err(|e| ZonalError::InvalidInput(format!("invalid GeoJSON crs: {e}")))
    };
    if let Some(s) = crs_obj.as_str() {
        return parse(s);
    }
    let crs_type = crs_obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let props = crs_obj.get("properties");
    if crs_type == "name" {
        let name = props
            .and_then(|p| p.get("name"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ZonalError::InvalidInput(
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
            return Err(ZonalError::InvalidInput(
                "invalid GeoJSON crs: type 'EPSG' requires properties.code".into(),
            ));
        };
        return parse(&raw);
    }
    Err(ZonalError::InvalidInput(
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
        let (gx, gy) = crs.from_lonlat_deg_raw(lon, lat);
        (gx + lon_shift_deg, gy)
    } else {
        crs.from_lonlat_deg_raw(lon + lon_shift_deg, lat)
    }
}

// ---------------------------------------------------------------------------------------------
// Polygon masks
// ---------------------------------------------------------------------------------------------

static WGS84: CrsModel = CrsModel::WGS84;

/// A zone geometry in WGS84 `(lon, lat)` degrees ([`exactcover::PolygonMask`], reachable through
/// `Deref`), plus the bounds of the incoming coordinates in their source CRS.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PolygonMask {
    inner: exactcover::PolygonMask,
    // Straight edges in projected coordinates need not be straight in WGS84.
    // Keep the original vertices so exactcover subdivides edges in source space.
    source_geometry: Option<std::sync::Arc<(CrsModel, exactcover::PolygonMask)>>,
    /// `[min_lon, min_lat, max_lon, max_lat]` of the mask (zero for an empty mask).
    pub bbox: [f64; 4],
    /// Raw `[min_x, min_y, max_x, max_y]` of the incoming coordinates in their source system,
    /// exact before the round trip through WGS84 (equals [`Self::bbox`] without a transform).
    pub raw_bbox: [f64; 4],
    /// `true` when the incoming coordinates were in a projected (non-geographic) CRS.
    pub coord_crs_projected: bool,
}

impl std::ops::Deref for PolygonMask {
    type Target = exactcover::PolygonMask;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Running bounds of raw coordinates seen by a transform closure.
struct RawBounds(Cell<[f64; 4]>);

impl RawBounds {
    fn new() -> Self {
        Self(Cell::new([
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]))
    }

    fn see(&self, x: f64, y: f64) {
        if x.is_finite() && y.is_finite() {
            let b = self.0.get();
            self.0
                .set([b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]);
        }
    }

    fn get(&self) -> Option<[f64; 4]> {
        let b = self.0.get();
        b.iter().all(|v| v.is_finite()).then_some(b)
    }
}

impl PolygonMask {
    /// Include edge samples when projecting a statistics grid envelope. A straight
    /// source segment can bow outside the bounds of its projected endpoints.
    pub fn densified_bbox_in_crs(&self, dst: &CrsModel) -> Option<[f64; 4]> {
        let (src, mask) = self.source();
        let mut bounds = self.bbox_in_crs(dst)?;
        if same_crs(src, dst) {
            return Some(bounds);
        }
        let project = transform_between(src, dst);
        let exteriors = mask.polygons().iter().filter_map(|p| p.first());
        let paths = exteriors
            .map(|ring| (ring, true))
            .chain(mask.lines().iter().map(|line| (line, false)));
        const SEGMENTS: u32 = 32;
        for (path, closed) in paths {
            let end = path.first().filter(|_| closed);
            for (&[x, y], &[u, v]) in path.iter().zip(path.iter().skip(1).chain(end)) {
                let dx = u - x;
                let dy = v - y;
                if dx == 0. && dy == 0. {
                    continue;
                }
                for i in 1..SEGMENTS {
                    let t = f64::from(i) / f64::from(SEGMENTS);
                    if let Some((u, v)) = project(x + t * dx, y + t * dy)
                        && u.is_finite()
                        && v.is_finite()
                    {
                        bounds = [
                            bounds[0].min(u),
                            bounds[1].min(v),
                            bounds[2].max(u),
                            bounds[3].max(v),
                        ];
                    }
                }
            }
        }
        Some(bounds)
    }

    /// Empty mask (e.g. a Feature with `"geometry": null`), producing zero-count null statistics.
    pub fn empty() -> Self {
        Self::default()
    }

    fn wrap(inner: exactcover::PolygonMask, raw: Option<[f64; 4]>) -> (Self, [f64; 4]) {
        let bbox = inner.bbox().unwrap_or([0.0; 4]);
        let raw_bbox = raw.unwrap_or(bbox);
        (
            Self {
                inner,
                source_geometry: None,
                bbox,
                raw_bbox,
                coord_crs_projected: false,
            },
            bbox,
        )
    }

    fn source(&self) -> (&CrsModel, &exactcover::PolygonMask) {
        match self.source_geometry.as_deref() {
            Some((crs, mask)) => (crs, mask),
            None => (&WGS84, &self.inner),
        }
    }

    /// The engine mask.
    #[inline]
    pub fn as_core(&self) -> &exactcover::PolygonMask {
        &self.inner
    }

    /// Wrap an engine mask (coordinates in WGS84 degrees).
    pub fn from_core(inner: exactcover::PolygonMask) -> Self {
        Self::wrap(inner, None).0
    }

    /// Build a mask from polygons, polylines and points in WGS84 `(lon, lat)` degrees.
    pub fn from_parts(
        polygons: Vec<exactcover::Polygon>,
        lines: Vec<exactcover::Ring>,
        points: Vec<[f64; 2]>,
    ) -> Result<Self, ZonalError> {
        let mut parts = Vec::new();
        if !polygons.is_empty() {
            parts.push(ZoneGeometry::MultiPolygon(polygons));
        }
        if !lines.is_empty() {
            parts.push(ZoneGeometry::MultiLineString(lines));
        }
        if !points.is_empty() {
            parts.push(ZoneGeometry::MultiPoint(points));
        }
        let geom = match parts.len() {
            0 => return Ok(Self::empty()),
            1 => parts.remove(0),
            _ => ZoneGeometry::GeometryCollection(parts),
        };
        Ok(Self::from_core(
            exactcover::PolygonMask::from_lonlat_geometry(&geom)?,
        ))
    }

    /// Parse a GeoJSON `Geometry`, `Feature`, or `FeatureCollection` in WGS84 degrees. Returns
    /// the mask and its bbox.
    pub fn from_geojson(val: &serde_json::Value) -> Result<(Self, [f64; 4]), ZonalError> {
        let inner = exactcover::PolygonMask::from_lonlat_geojson(val).map_err(|err| match err {
            ZonalError::InvalidInput(message) if message.contains("outside WGS84") => {
                let detail = message.split(';').next().unwrap_or(&message);
                ZonalError::InvalidInput(format!("{detail}. For projected coordinates specify coord_crs or include a GeoJSON crs member"))
            }
            other => other,
        })?;
        Ok(Self::wrap(inner, None))
    }

    /// [`Self::from_geojson`] for coordinates mapped to WGS84 `(lon, lat)` by `to_lonlat`.
    pub fn from_geojson_with(
        val: &serde_json::Value,
        to_lonlat: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let raw = RawBounds::new();
        let inner = exactcover::PolygonMask::from_geojson_with(val, |x, y| {
            raw.see(x, y);
            to_lonlat(x, y)
        })?;
        Ok(Self::wrap(inner, raw.get()))
    }

    /// Build a mask from a [`ZoneGeometry`] in WGS84 degrees.
    pub fn from_zone_geometry(geom: &ZoneGeometry) -> Result<(Self, [f64; 4]), ZonalError> {
        Ok(Self::wrap(
            exactcover::PolygonMask::from_lonlat_geometry(geom)?,
            None,
        ))
    }

    /// [`Self::from_zone_geometry`] for coordinates mapped to WGS84 `(lon, lat)` by `to_lonlat`.
    pub fn from_zone_geometry_with(
        geom: &ZoneGeometry,
        to_lonlat: impl Fn(f64, f64) -> Option<(f64, f64)>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let raw = RawBounds::new();
        let inner = exactcover::PolygonMask::from_geometry_with(geom, |x, y| {
            raw.see(x, y);
            to_lonlat(x, y)
        })?;
        Ok(Self::wrap(inner, raw.get()))
    }

    /// The dominant geometry kind (polygon > line > point); `Point` for an empty mask.
    pub fn geom_kind(&self) -> GeomKind {
        self.inner.kind().unwrap_or(GeomKind::Point)
    }

    /// Rasterize onto a `w × h` north-up grid covering `bbox` (in the mask's coordinates) with
    /// GDAL `ALL_TOUCHED=TRUE` semantics; antimeridian-aware when `geographic`.
    pub fn rasterize_all_touched_bbox(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        geographic: bool,
    ) -> Vec<bool> {
        let n = w.saturating_mul(h);
        let kind = if geographic {
            GridKind::Geographic
        } else {
            GridKind::Planar
        };
        let (Ok(wu), Ok(hu)) = (u32::try_from(w), u32::try_from(h)) else {
            return vec![false; n];
        };
        Grid::from_bbox(bbox, wu, hu, kind)
            .and_then(|grid| {
                if let Some((src, mask)) = self.source_geometry.as_deref() {
                    mask.rasterize_all_touched_with(&grid, transform_between(src, &WGS84))
                } else {
                    self.inner.rasterize_all_touched(&grid)
                }
            })
            .unwrap_or_else(|_| vec![false; n])
    }
}

/// The geometry kind of a mask (`Point` for an empty mask).
pub fn geom_kind_for_mask(pm: &PolygonMask) -> GeomKind {
    pm.geom_kind()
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
    source_geometry: impl FnOnce() -> Result<exactcover::PolygonMask, ZonalError>,
) -> Result<(PolygonMask, [f64; 4]), ZonalError> {
    let (mut mask, bbox) = built?;
    if let Some(source) = crs.filter(|c| !c.is_wgs84_degrees()) {
        mask.coord_crs_projected = !source.is_geographic();
        mask.source_geometry = Some(std::sync::Arc::new((source.clone(), source_geometry()?)));
    }
    Ok((mask, bbox))
}

impl PolygonMaskCrsExt for PolygonMask {
    fn from_geojson_in_crs(
        val: &serde_json::Value,
        coord_crs: Option<&CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let owned_geojson_crs = if coord_crs.is_none() {
            extract_geojson_crs(val)?
        } else {
            None
        };
        let effective = coord_crs.or(owned_geojson_crs.as_ref());
        let built = match effective {
            Some(crs) => Self::from_geojson_with(val, |x, y| Some(crs.to_lonlat_deg_raw(x, y))),
            None => Self::from_geojson(val),
        };
        finish_crs_mask(built, effective, || {
            exactcover::PolygonMask::from_geojson(val)
        })
    }

    fn from_zone_geometry_in_crs(
        geom: &ZoneGeometry,
        effective_crs: Option<&CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let built = match effective_crs {
            Some(crs) => {
                Self::from_zone_geometry_with(geom, |x, y| Some(crs.to_lonlat_deg_raw(x, y)))
            }
            None => Self::from_zone_geometry(geom),
        };
        finish_crs_mask(built, effective_crs, || {
            exactcover::PolygonMask::from_geometry(geom)
        })
    }

    fn bbox_in_crs(&self, dst_crs: &CrsModel) -> Option<[f64; 4]> {
        let (src, mask) = self.source();
        if same_crs(src, dst_crs) {
            return mask.bbox();
        }
        mask.bbox_in_grid(transform_between(src, dst_crs))
    }

    fn rasterize_all_touched_in_crs(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &CrsModel,
    ) -> Vec<bool> {
        let (src, mask) = self.source();
        let n = w.saturating_mul(h);
        let kind = if dst_crs.is_geographic() {
            GridKind::Geographic
        } else {
            GridKind::Planar
        };
        let (Ok(wu), Ok(hu)) = (u32::try_from(w), u32::try_from(h)) else {
            return vec![false; n];
        };
        Grid::from_bbox(bbox, wu, hu, kind)
            .and_then(|grid| {
                if same_crs(src, dst_crs) {
                    mask.rasterize_all_touched(&grid)
                } else {
                    // Keep source edges intact so exactcover subdivides them adaptively
                    // in pixel space; projecting vertices first loses cells touched only
                    // by the curve between those vertices.
                    mask.rasterize_all_touched_with(&grid, transform_between(src, dst_crs))
                }
            })
            .unwrap_or_else(|_| vec![false; n])
    }

    fn rasterize_all_touched_bits_in_crs(
        &self,
        w: usize,
        h: usize,
        bbox: [f64; 4],
        dst_crs: &CrsModel,
    ) -> (Vec<u32>, usize) {
        let bools = self.rasterize_all_touched_in_crs(w, h, bbox, dst_crs);
        // Pack word-at-a-time on the calling thread: avoids spawning 2-8 threads per call
        // at >= 4096 words in exactcover's parallel packer, which regresses under server load.
        let (chunks, tail) = bools.as_chunks::<32>();
        let mut words = Vec::with_capacity(bools.len().div_ceil(32));
        let mut covered = 0usize;
        for chunk in chunks {
            let mut word = 0u32;
            for (bit, &on) in chunk.iter().enumerate() {
                word |= u32::from(on) << bit;
            }
            covered += word.count_ones() as usize;
            words.push(word);
        }
        if !tail.is_empty() {
            let mut word = 0u32;
            for (bit, &on) in tail.iter().enumerate() {
                word |= u32::from(on) << bit;
            }
            covered += word.count_ones() as usize;
            words.push(word);
        }
        (words, covered)
    }
}

// ---------------------------------------------------------------------------------------------
// Cell areas
// ---------------------------------------------------------------------------------------------

fn is_equal_area_projection(crs: &CrsModel) -> bool {
    matches!(
        crs.projection(),
        Projection::Albers(_)
            | Projection::Laea(_)
            | Projection::CylindricalEqualArea(_)
            | Projection::EqualEarth(_)
            | Projection::Sinusoidal(_)
    )
}

/// The cheapest exact WGS84 ground-area model for cells of `grid` (in `crs`) over `window`:
/// closed-form for axis-aligned geographic and Web Mercator grids and for ellipsoidal equal-area
/// projections, otherwise the Jacobian lattice of the CRS's inverse mapping.
pub fn cell_areas_in_crs(crs: &CrsModel, grid: &Grid, window: Window) -> CellAreas {
    let t = grid.affine();
    if t.is_axis_aligned() {
        if crs.is_geographic() {
            return CellAreas::geographic(grid, window);
        }
        if crs.is_web_mercator() {
            return CellAreas::axis_aligned(
                grid,
                window,
                |x| cogzilla_proj::mercator_to_lonlat_deg(x, 0.0).0,
                |y| cogzilla_proj::mercator_to_lonlat_deg(0.0, y).1,
            );
        }
    }
    let mapped = CellAreas::from_mapping(grid, window, |x, y| crs.to_lonlat_deg_raw(x, y));
    // Every cell of an ellipsoidal equal-area projection has the same ground area; a spherical
    // one does not once measured on the ellipsoid, which the mapped lattice reveals.
    if is_equal_area_projection(crs)
        && mapped.is_constant()
        && let Ok(constant) = CellAreas::equal_area(grid, crs.linear_unit().metres())
    {
        let (a, b) = (constant.at(0, 0), mapped.at(0, 0));
        if (a - b).abs() <= 1e-6 * a.abs().max(b.abs()) {
            return constant;
        }
    }
    mapped
}

/// Covered ground areas of a projected polygon mask, reusing a precomputed polygon [`Coverage`]:
/// closed-form clipping for geographic and equal-area cells, otherwise measured through
/// `to_lonlat` (grid coordinates to degrees).
pub fn covered_areas_for_with(
    projected: &ProjectedMask,
    cells: &CellAreas,
    coverage: &Coverage,
    to_lonlat: impl Fn(f64, f64) -> (f64, f64),
) -> Result<CoveredAreas, ZonalError> {
    match projected.integrate_area_for(cells, coverage) {
        Ok(areas) => Ok(areas),
        Err(ZonalError::InvalidInput(_)) => {
            projected.integrate_area_for_with(cells, coverage, to_lonlat)
        }
        Err(e) => Err(e),
    }
}

/// Covered ground areas of a projected polygon mask: closed-form clipping for geographic and
/// equal-area cells, otherwise measured through `to_lonlat` (grid coordinates to degrees).
pub fn covered_areas_with(
    projected: &ProjectedMask,
    cells: &CellAreas,
    to_lonlat: impl Fn(f64, f64) -> (f64, f64),
) -> Result<CoveredAreas, ZonalError> {
    match projected.integrate_area(cells) {
        Ok(areas) => Ok(areas),
        Err(ZonalError::InvalidInput(_)) => projected.integrate_area_with(cells, to_lonlat),
        Err(e) => Err(e),
    }
}

// ---------------------------------------------------------------------------------------------
// Mask projection and prepared zonal geometry
// ---------------------------------------------------------------------------------------------

/// Project a [`PolygonMask`] (WGS84 lon/lat) onto `grid`'s pixel grid in `crs`. A GCP warp maps
/// CRS coordinates straight to pixels through an identity pixel-space grid.
pub fn project_mask_to_grid(
    pm: &PolygonMask,
    crs: &CrsModel,
    grid: &GridDesc<'_>,
    is_geo: bool,
) -> Result<ProjectedMask, ZonalError> {
    let (src, mask) = pm.source();
    match grid.gcp_poly {
        None => {
            let ec = ec_grid(&grid.pixel_to_crs, grid.width, grid.height, is_geo)?;
            if same_crs(src, crs) {
                Ok(mask.project(&ec))
            } else {
                Ok(mask.project_with(&ec, transform_between(src, crs)))
            }
        }
        Some(poly) => {
            let identity = Affine2D {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: 1.0,
                f: 0.0,
            };
            let ec = ec_grid(&identity, grid.width, grid.height, false)?;
            let to_grid = transform_between(src, crs);
            Ok(mask.project_with(&ec, |x, y| {
                let (sx, sy) = to_grid(x, y)?;
                Some(poly.crs_to_pixel(sx, sy))
            }))
        }
    }
}

/// How the cells of a projected mask's grid map to the ground.
#[derive(Clone, Copy)]
pub enum GroundMapping<'a> {
    /// Grid coordinates are in `crs` (geographic, Web Mercator, equal-area or any projection).
    Crs(&'a CrsModel),
    /// Grid coordinates are pixels of a GCP-warped raster in `crs`.
    Gcp {
        /// The raster's CRS.
        crs: &'a CrsModel,
        /// The GCP polynomial between pixels and CRS coordinates.
        poly: &'a GcpPoly,
    },
    /// Grid coordinates map to `(lon, lat)` degrees through the closure.
    Mapped(&'a dyn Fn(f64, f64) -> (f64, f64)),
}

impl std::fmt::Debug for GroundMapping<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Crs(c) => f.debug_tuple("Crs").field(c).finish(),
            Self::Gcp { crs, .. } => f
                .debug_struct("Gcp")
                .field("crs", crs)
                .finish_non_exhaustive(),
            Self::Mapped(_) => f.write_str("Mapped(..)"),
        }
    }
}

impl GroundMapping<'_> {
    #[allow(clippy::wrong_self_convention)]
    fn to_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        match self {
            Self::Crs(crs) => crs.to_lonlat_deg_raw(x, y),
            Self::Gcp { crs, poly } => {
                let (sx, sy) = poly.pixel_to_crs(x, y);
                crs.to_lonlat_deg_raw(sx, sy)
            }
            Self::Mapped(f) => f(x, y),
        }
    }
}

/// The owned parts of a [`ZonalGeom`] (see [`ZonalGeom::into_parts`]).
#[derive(Debug, Clone)]
pub struct ZonalGeomParts {
    /// The zone's geometry kind.
    pub kind: GeomKind,
    /// Per-cell coverage over the zone window.
    pub coverage: Coverage,
    /// Covered ground areas (polygon zones).
    pub covered: Option<CoveredAreas>,
    /// Full-cell areas when covered areas are exactly `coverage * cell area`.
    pub full_cells: Option<CellAreas>,
    /// Per-cell geodesic line lengths in metres (line zones).
    pub line_len_m: Option<Vec<f64>>,
    /// Polygon area in squared pixels including any part outside the grid (polygon zones).
    pub total_area_px: Option<f64>,
}

/// A zone prepared for exact zonal statistics on one grid window: the projected mask's coverage
/// and the physical weights (covered ground areas, line lengths) its geometry kind needs.
#[derive(Debug, Clone)]
pub struct ZonalGeom {
    projected: ProjectedMask,
    coverage: Coverage,
    covered: Option<CoveredAreas>,
    /// Full-cell areas, kept when every covered area is exactly `coverage * cell area`.
    full_cells: Option<CellAreas>,
    line_len_m: Option<Vec<f64>>,
    total_area_px: Option<f64>,
}

impl ZonalGeom {
    /// Prepare `projected` (a mask projected with [`project_mask_to_grid`] or
    /// [`exactcover::PolygonMask::project`]) using `ground` for areas and lengths. Fails when the
    /// window exceeds `max_cells` cells.
    pub fn new(
        projected: ProjectedMask,
        ground: GroundMapping<'_>,
        max_cells: usize,
    ) -> Result<Self, ZonalError> {
        let coverage = projected.coverage_with_limit(max_cells)?;
        let window = coverage.window();
        let grid = *projected.grid();
        let (covered, full_cells, line_len_m, total_area_px) = match projected.kind() {
            Some(GeomKind::Polygon) => {
                let cells = match ground {
                    GroundMapping::Crs(crs) => cell_areas_in_crs(crs, &grid, window),
                    other => CellAreas::from_mapping(&grid, window, |x, y| other.to_lonlat(x, y)),
                };
                let covered = covered_areas_for_with(&projected, &cells, &coverage, |x, y| {
                    ground.to_lonlat(x, y)
                })?;
                let full_cells = covered.matches_cell_product().then_some(cells);
                let total_area_px = projected.union_area_px_for(&coverage);
                (Some(covered), full_cells, None, Some(total_area_px))
            }
            Some(GeomKind::Line) => {
                let lengths = if matches!(ground, GroundMapping::Crs(c) if c.is_wgs84_degrees())
                    && grid.is_geographic()
                {
                    projected.line_lengths_m()?
                } else {
                    projected.line_lengths_m_with(|x, y| ground.to_lonlat(x, y))?
                };
                (None, None, Some(lengths), None)
            }
            _ => (None, None, None, None),
        };
        Ok(Self {
            projected,
            coverage,
            covered,
            full_cells,
            line_len_m,
            total_area_px,
        })
    }

    /// The projected mask.
    #[inline]
    pub fn projected(&self) -> &ProjectedMask {
        &self.projected
    }

    /// Per-cell coverage over [`Self::window`].
    #[inline]
    pub fn coverage(&self) -> &Coverage {
        &self.coverage
    }

    /// The grid window the zone touches.
    #[inline]
    pub fn window(&self) -> Window {
        self.coverage.window()
    }

    /// The zone's geometry kind (`Point` for an empty mask).
    #[inline]
    pub fn kind(&self) -> GeomKind {
        self.projected.kind().unwrap_or(GeomKind::Point)
    }

    /// Covered ground areas (polygon zones).
    #[inline]
    pub fn covered_areas(&self) -> Option<&CoveredAreas> {
        self.covered.as_ref()
    }

    /// Full-cell ground areas of a polygon zone whose covered areas are exactly
    /// `coverage * cell area` (no boundary cell needs clipping), e.g. for a GPU reduction that
    /// weights coverage by per-row areas. `None` otherwise.
    #[inline]
    pub fn full_cell_areas(&self) -> Option<&CellAreas> {
        self.full_cells.as_ref()
    }

    /// Per-cell geodesic line lengths in metres (line zones).
    #[inline]
    pub fn line_lengths_m(&self) -> Option<&[f64]> {
        self.line_len_m.as_deref()
    }

    /// Polygon area in squared pixels, including any part outside the grid (polygon zones).
    #[inline]
    pub fn total_area_px(&self) -> Option<f64> {
        self.total_area_px
    }

    /// Take the prepared parts apart (e.g. to keep the coverage and weights without the
    /// projected geometry).
    pub fn into_parts(self) -> ZonalGeomParts {
        ZonalGeomParts {
            kind: self.kind(),
            coverage: self.coverage,
            covered: self.covered,
            full_cells: self.full_cells,
            line_len_m: self.line_len_m,
            total_area_px: self.total_area_px,
        }
    }

    /// The engine weights for [`exactcover::weighted_stats`].
    pub fn weights(&self) -> ZonalWeights<'_> {
        match (&self.covered, &self.line_len_m) {
            (Some(areas), _) => ZonalWeights::Polygon {
                areas: AreaWeights::Covered(areas),
                total_area_px: self.total_area_px,
            },
            (None, Some(len)) => ZonalWeights::Line { length_m: len },
            (None, None) => ZonalWeights::Point,
        }
    }

    /// Exact weighted statistics of `pixels` (row-major over [`Self::window`]).
    pub fn stats<T: exactcover::Sample>(
        &self,
        pixels: &[T],
        description: &str,
        opts: &StatsOptions,
    ) -> Result<BandStats, ZonalError> {
        let core = opts.zonal_core();
        let stats = exactcover::weighted_stats(pixels, &self.coverage, self.weights(), &core)?;
        Ok(BandStats::from_engine(
            stats,
            description,
            StatsFlavor::Zonal,
            &core,
            opts.hist_dtype,
        ))
    }

    /// [`Self::stats`] as TiTiler JSON.
    pub fn stats_json<T: exactcover::Sample>(
        &self,
        pixels: &[T],
        description: &str,
        opts: &StatsOptions,
    ) -> Result<serde_json::Value, ZonalError> {
        self.stats(pixels, description, opts).map(|s| s.to_json())
    }
}

// ---------------------------------------------------------------------------------------------
// Burning
// ---------------------------------------------------------------------------------------------

/// Canonical label burn mode selector parsed from user strings across Python and ML (#3326).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BurnModeKind {
    Constant,
    ClassId,
    InstanceId,
    Fractional,
}

impl BurnModeKind {
    /// Parse a burn mode string (`constant`/`binary`, `class_id`/`class`,
    /// `instance_id`/`instance`, `fractional`/`exact_fractional`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "constant" | "binary" => Ok(Self::Constant),
            "class_id" | "class" => Ok(Self::ClassId),
            "instance_id" | "instance" => Ok(Self::InstanceId),
            "fractional" | "exact_fractional" => Ok(Self::Fractional),
            other => Err(format!("unsupported label burn mode {other:?}")),
        }
    }
}

/// Vector-to-raster label burning mode (Cogzilla's request shape; see [`exactcover::BurnMode`]).
#[derive(Debug, Clone)]
pub enum BurnMode<'a> {
    /// Burn `fill_value` into pixels covered by any feature (binary mask), as `i32` labels.
    Constant {
        /// Value burned into covered pixels.
        fill_value: i32,
        /// Value of pixels no feature covers.
        background: i32,
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection.
        all_touched: bool,
    },
    /// Burn the integer class read from feature property `attribute`, as `i32` labels.
    ClassId {
        /// Feature property holding the class.
        attribute: &'a str,
        /// Optional map from string property values to class ids.
        class_map: Option<&'a HashMap<String, i32>>,
        /// Value of pixels no feature covers.
        background: i32,
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection.
        all_touched: bool,
        /// Rule for pixels covered by several features.
        merge: BurnMerge,
    },
    /// Burn 1-based sequential instance ids (`0` = background) as `u32` labels.
    InstanceId {
        /// GDAL `ALL_TOUCHED=TRUE` pixel selection.
        all_touched: bool,
        /// Rule for pixels covered by several features.
        merge: BurnMerge,
    },
    /// Burn exact sub-pixel polygon coverage: one foreground plane when `attribute` is `None`,
    /// otherwise `num_classes` planes indexed by the feature's `attribute` class.
    ExactFractional {
        /// Feature property holding the class index (`None`: single foreground plane).
        attribute: Option<&'a str>,
        /// Number of class planes (must be `>= 1` with an attribute; ignored otherwise).
        num_classes: usize,
        /// Optional map from string property values to class indices.
        class_map: Option<&'a HashMap<String, usize>>,
        /// Cap on the label tensor size (default [`DEFAULT_MAX_BURN_BYTES`]).
        max_bytes: Option<usize>,
    },
}

/// Default cap on a burned label tensor's size in bytes.
pub const DEFAULT_MAX_BURN_BYTES: usize = exactcover::Burner::DEFAULT_MAX_BYTES;

impl<'a> BurnMode<'a> {
    fn engine(&self) -> Result<(exactcover::BurnMode<'a>, Option<usize>), ZonalError> {
        Ok(match *self {
            Self::Constant {
                fill_value,
                background,
                all_touched,
            } => (
                exactcover::BurnMode::Constant {
                    fill_value,
                    background,
                    all_touched,
                },
                None,
            ),
            Self::ClassId {
                attribute,
                class_map,
                background,
                all_touched,
                merge,
            } => (
                exactcover::BurnMode::ClassId {
                    attribute,
                    class_map,
                    background,
                    all_touched,
                    merge,
                },
                None,
            ),
            Self::InstanceId { all_touched, merge } => (
                exactcover::BurnMode::InstanceId { all_touched, merge },
                None,
            ),
            Self::ExactFractional {
                attribute,
                num_classes,
                class_map,
                max_bytes,
            } => {
                let mode = match attribute {
                    None => exactcover::BurnMode::FractionalForeground,
                    Some(attribute) => exactcover::BurnMode::FractionalClasses {
                        attribute,
                        num_classes: NonZeroUsize::new(num_classes).ok_or_else(|| {
                            ZonalError::InvalidInput(
                                "ExactFractional with attribute requires num_classes >= 1".into(),
                            )
                        })?,
                        class_map,
                    },
                };
                (mode, max_bytes)
            }
        })
    }
}

/// Output tensor produced by [`burn_zones_to_grid`] and [`burn_zone_iter_to_grid`].
#[derive(Debug, Clone, PartialEq)]
pub enum BurnedLabels {
    /// Row-major `(H, W)` labels from `Constant` / `ClassId`.
    I32 {
        data: Vec<i32>,
        width: u32,
        height: u32,
    },
    /// Row-major `(H, W)` instance ids from `InstanceId`.
    U32 {
        data: Vec<u32>,
        width: u32,
        height: u32,
    },
    /// Plane-major `(K, H, W)` coverage in `[0, 1]` from `ExactFractional`.
    FractionalF32 {
        data: Vec<f32>,
        classes: usize,
        width: u32,
        height: u32,
    },
}

impl From<exactcover::Labels> for BurnedLabels {
    fn from(l: exactcover::Labels) -> Self {
        let (width, height) = (l.width, l.height);
        match l.data {
            exactcover::LabelData::I32(data) => Self::I32 {
                data,
                width,
                height,
            },
            exactcover::LabelData::U32(data) => Self::U32 {
                data,
                width,
                height,
            },
            exactcover::LabelData::Fractions { data, classes } => Self::FractionalF32 {
                data,
                classes,
                width,
                height,
            },
            // `LabelData` is non-exhaustive; every current variant is handled above.
            #[allow(unreachable_patterns)]
            _ => Self::I32 {
                data: Vec::new(),
                width,
                height,
            },
        }
    }
}

fn same_crs(a: &CrsModel, b: &CrsModel) -> bool {
    std::ptr::eq(a, b) || a == b
}

fn transform_between<'a>(
    src: &'a CrsModel,
    dst: &'a CrsModel,
) -> impl Fn(f64, f64) -> Option<(f64, f64)> + 'a {
    let identity = same_crs(src, dst);
    move |x, y| {
        if identity {
            return Some((x, y));
        }
        let (lon, lat) = src.to_lonlat_deg_raw(x, y);
        Some(dst.from_lonlat_deg_raw(lon, lat))
    }
}

fn burn_with<F>(
    target_crs: &CrsModel,
    target_affine: Affine2D,
    width: u32,
    height: u32,
    features: impl IntoIterator<Item = Result<F, ZonalError>>,
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, ZonalError>
where
    F: std::borrow::Borrow<ZoneFeature>,
{
    let grid = ec_grid(&target_affine, width, height, target_crs.is_geographic())?;
    let (mode, max_bytes) = mode.engine()?;
    let reproject = transform_between(source_crs, target_crs);
    let mut burner = exactcover::Burner::new(&grid, mode)?;
    if let Some(n) = max_bytes {
        burner = burner.max_bytes(n);
    }
    if !same_crs(source_crs, target_crs) {
        let mut burner = burner.reproject(reproject);
        for feat in features {
            let f = feat?;
            let f = f.borrow();
            burner.push_geometry(&f.geometry, &f.properties)?;
        }
        Ok(burner.finish()?.into())
    } else {
        for feat in features {
            let f = feat?;
            let f = f.borrow();
            burner.push_geometry(&f.geometry, &f.properties)?;
        }
        Ok(burner.finish()?.into())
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
    burn_with(
        target_crs,
        target_affine,
        width,
        height,
        features.iter().map(Ok),
        source_crs,
        mode,
    )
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
    burn_with(
        target_crs,
        target_affine,
        width,
        height,
        features,
        source_crs,
        mode,
    )
}

// ---------------------------------------------------------------------------------------------
// Exact-grid statistics
// ---------------------------------------------------------------------------------------------

fn exact_grid_stats<T: exactcover::Sample>(
    planes: &[(&str, &str, &[T])],
    grid_bbox: [f64; 4],
    grid_crs: &CrsModel,
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    let kind = if grid_crs.is_geographic() {
        GridKind::Geographic
    } else {
        GridKind::Planar
    };
    let grid = match (u32::try_from(win_w), u32::try_from(win_h)) {
        (Ok(w), Ok(h)) => Grid::from_bbox(grid_bbox, w, h, kind).ok(),
        _ => None,
    };
    let Some(grid) = grid else {
        let mut out = serde_json::Map::new();
        for &(key, desc, _) in planes {
            out.insert(
                key.to_string(),
                crate::band_stats::compute_f32_band_stats(&[], desc, opts),
            );
        }
        return Ok(serde_json::Value::Object(out));
    };
    compute_exact_polygon_stats_on_grid(planes, &grid, grid_crs, pm, opts)
}

/// Exact statistics on an affine grid, including rotated or sheared pixel axes.
/// Each band plane covers the whole grid in row-major order.
pub fn compute_exact_polygon_stats_on_grid<T: exactcover::Sample>(
    planes: &[(&str, &str, &[T])],
    grid: &Grid,
    crs: &CrsModel,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    let mut out = serde_json::Map::new();
    let core = opts.zonal_core();
    let bands: Vec<&[T]> = planes.iter().map(|&(_, _, data)| data).collect();
    let (src, mask) = pm.source();
    let stats = if crs.is_wgs84_degrees() && pm.source_geometry.is_none() {
        exactcover::zonal_stats(grid, mask, &bands, &core)?
    } else {
        // The forward closure receives source coordinates, while ground areas
        // always need the inverse mapping from the destination to WGS84.
        let mapping = exactcover::CrsMapping {
            lonlat_to_grid: &transform_between(src, crs),
            grid_to_lonlat: &|x, y| crs.to_lonlat_deg_raw(x, y),
        };
        exactcover::zonal_stats_with(grid, mask, &bands, &core, Some(mapping))?
    };
    for (&(key, desc, _), s) in planes.iter().zip(stats) {
        out.insert(
            key.to_string(),
            BandStats::from_engine(s, desc, StatsFlavor::Zonal, &core, opts.hist_dtype).to_json(),
        );
    }
    Ok(serde_json::Value::Object(out))
}

/// Exact coverage-weighted & ellipsoidal-area-weighted zonal statistics over pre-rendered band
/// planes on a WGS84 geographic grid covering `wgs_bbox`. Each `planes` entry is
/// `(key, description, pixels)` with `pixels.len() == win_w * win_h`; the result is a JSON
/// object keyed by `key`.
pub fn compute_exact_grid_polygon_stats(
    planes: &[(&str, &str, &[f32])],
    wgs_bbox: [f64; 4],
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    exact_grid_stats(planes, wgs_bbox, &WGS84, win_w, win_h, pm, opts)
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
    exact_grid_stats(planes, wgs_bbox, &WGS84, win_w, win_h, pm, opts)
}

/// [`compute_exact_grid_polygon_stats`] on a grid in `grid_crs` covering `grid_bbox`, preserving
/// metric pixels for cross-UTM / shifted-origin evaluation without degree distortion.
pub fn compute_exact_grid_polygon_stats_in_crs(
    planes: &[(&str, &str, &[f32])],
    grid_bbox: [f64; 4],
    grid_crs: &CrsModel,
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    exact_grid_stats(planes, grid_bbox, grid_crs, win_w, win_h, pm, opts)
}

/// `f64` twin of [`compute_exact_grid_polygon_stats_in_crs`].
pub fn compute_exact_grid_polygon_stats_in_crs_f64(
    planes: &[(&str, &str, &[f64])],
    grid_bbox: [f64; 4],
    grid_crs: &CrsModel,
    win_w: usize,
    win_h: usize,
    pm: &PolygonMask,
    opts: &StatsOptions,
) -> Result<serde_json::Value, ZonalError> {
    exact_grid_stats(planes, grid_bbox, grid_crs, win_w, win_h, pm, opts)
}

/// Serialize a [`ZoneGeometry`] directly to RFC 7946 GeoJSON (reprojected to WGS84 when
/// `effective_crs` is `Some`).
pub fn zone_geometry_to_geojson(
    geom: &ZoneGeometry,
    effective_crs: Option<&CrsModel>,
) -> serde_json::Value {
    match effective_crs {
        Some(crs) => geom.to_geojson_with(|x, y| crs.to_lonlat_deg_raw(x, y)),
        None => geom.to_geojson(),
    }
}

/// A zone attribute value as JSON.
pub fn zone_value_to_json(val: &exactcover::ZoneValue) -> serde_json::Value {
    val.to_json()
}

#[cfg(test)]
mod burn_tests;
#[cfg(test)]
mod coverage_tests;
#[cfg(test)]
mod reducers_tests;
#[cfg(test)]
mod tests;
