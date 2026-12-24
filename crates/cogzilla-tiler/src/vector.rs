#![warn(missing_docs)]

//! Vector GeoJSON and Mapbox Vector Tile (.mvt / .pbf) extraction bridge over
//! `cogzilla_kernel::vector` (`march_contours`, `march_isobands`, `polygonize_grid`, and `mvt`, #734 / #788).
//!
//! Supports both:
//! - Pixel-center `+0.5` bounding-box / preview grids (`GET /{cog,stac,zarr}/contours`)
//! - Vertex-aligned `(N+1) x (N+1)` tile-corner lattices (`GET /*/tiles/{tms}/{z}/{x}/{y}.{mvt,pbf,geojson}`)
//!
//! so adjacent vector tiles match boundary crossings with zero topological gap.

use std::sync::Arc;

use crate::vector_grid::polygon_rings;
pub use crate::vector_grid::{ContourGrid, ScalarGridValues};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::vector::mvt::{self, Layer as MvtLayer, Value as MvtValue};
use cogzilla_kernel::vector::orient_ring_y_up;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::SampleType;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use crate::plan::{EncodedOutput, RenderPath, RenderPlan, TilerOutputFormat};
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use cogzilla_tms::GeoBox;

use super::bbox::{ExactF64RenderRequest, render_bbox_with_request};
use crate::exact_f64::sample_exact_array_with_expr;

/// Maximum number of contour levels per extraction.
pub const MAX_CONTOUR_LEVELS: usize = 256;
/// Default interval between contour levels, in sample units.
pub const DEFAULT_CONTOUR_INCREMENT: f64 = 35.0;
/// Default maximum contour preview dimension, in pixels.
pub const DEFAULT_CONTOUR_MAX_SIZE: u32 = 512;
/// Maximum number of vertices per extraction.
pub const MAX_CONTOUR_VERTICES: usize = 500_000;
/// Maximum encoded contour response size, in bytes.
pub const MAX_CONTOUR_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Output wire encoding for vector endpoints and tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorTileFormat {
    /// GeoJSON feature collection.
    GeoJson,
    /// Mapbox Vector Tile protobuf.
    Mvt,
}

impl VectorTileFormat {
    /// Canonical filename extension.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeoJson => "geojson",
            Self::Mvt => "mvt",
        }
    }

    /// Parse a filename extension, accepting pbf as an alias for mvt.
    pub fn from_ext(ext: &str) -> Option<Self> {
        match ext.trim().to_ascii_lowercase().as_str() {
            "geojson" => Some(Self::GeoJson),
            "mvt" | "pbf" => Some(Self::Mvt),
            _ => None,
        }
    }

    /// Media type of the encoded output.
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::GeoJson => "application/geo+json",
            Self::Mvt => "application/vnd.mapbox-vector-tile",
        }
    }
}

impl std::fmt::Display for VectorTileFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for VectorTileFormat {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_ext(s).ok_or_else(|| {
            cogzilla_raster::ParseEnumError(format!(
                "unknown vector tile format '{s}' (expected one of: geojson, mvt, pbf)"
            ))
        })
    }
}

/// Vector extraction algorithm selected via `?algorithm=` (the plan-level type).
pub use crate::plan::VectorExtractMode;

impl VectorExtractMode {
    /// MVT layer name for this mode; same as [`Self::as_str`].
    #[deprecated(note = "use `as_str`")]
    pub const fn layer_name(self) -> &'static str {
        self.as_str()
    }

    /// Resolve the required algorithm for a vector tile.
    pub fn from_tile_algorithm(alg: Option<&str>) -> Result<Self, TilerError> {
        match alg.map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("contours") => Ok(Self::Contours),
            Some(s) if s.eq_ignore_ascii_case("isobands") => Ok(Self::Isobands),
            Some(s) if s.eq_ignore_ascii_case("polygonize") => Ok(Self::Polygonize),
            _ => Err(TilerError::BadRequest(
                "vector tile output (.mvt, .pbf, .geojson) requires algorithm=contours, isobands, or polygonize".into(),
            )),
        }
    }

    /// Resolve a contour request, defaulting to contour lines.
    pub fn from_contours_route_algorithm(alg: Option<&str>) -> Result<Self, TilerError> {
        match alg.map(str::trim) {
            None => Ok(Self::Contours),
            Some(s) if s.eq_ignore_ascii_case("contours") => Ok(Self::Contours),
            Some(s) if s.eq_ignore_ascii_case("isobands") => Ok(Self::Isobands),
            Some(s) if s.eq_ignore_ascii_case("polygonize") => Ok(Self::Polygonize),
            Some(other) => Err(TilerError::BadRequest(format!(
                "unsupported vector algorithm '{other}' on /contours (expected contours, isobands, or polygonize)"
            ))),
        }
    }
}

pub use crate::plan::ContourExtractSpec;

#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) struct VectorPlanSpec<'a> {
    pub(crate) band_1based: u16,
    pub(crate) math: Option<&'a crate::ExprProgram>,
    mode: VectorExtractMode,
    spec: &'a ContourExtractSpec,
    mvt_buffer: i32,
    corner_lattice: bool,
    format: &'a TilerOutputFormat,
}

#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) fn extract_vector_spec(plan: &RenderPlan) -> Option<VectorPlanSpec<'_>> {
    let RenderStyle::Vector {
        band_1based,
        math,
        mode,
        spec,
        mvt_buffer,
        corner_lattice,
        ..
    } = &plan.style
    else {
        return None;
    };
    Some(VectorPlanSpec {
        band_1based: *band_1based,
        math: math.as_ref(),
        mode: *mode,
        spec,
        mvt_buffer: *mvt_buffer,
        corner_lattice: *corner_lattice,
        format: &plan.format,
    })
}

#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
impl VectorPlanSpec<'_> {
    pub(crate) fn sample_geobox(&self, target: &GeoBox) -> Result<GeoBox, TilerError> {
        vector_sample_geobox(target, self.mode, self.corner_lattice)
    }

    pub(crate) fn encode(
        &self,
        values: impl Into<ScalarGridValues>,
        target_geobox: &GeoBox,
        clip_bbox: [f64; 4],
        sample_geobox: &GeoBox,
        geojson_crs: Option<&CrsModel>,
    ) -> Result<EncodedOutput, TilerError> {
        encode_vector_grid(
            values.into(),
            &EncodeVectorGridParams {
                target_geobox,
                clip_bbox,
                grid_w: sample_geobox.width,
                grid_h: sample_geobox.height,
                mode: self.mode,
                spec: self.spec,
                mvt_buffer: self.mvt_buffer,
                corner_lattice: self.corner_lattice,
                format: self.format,
                geojson_crs,
            },
        )
    }
}

/// Compute the sampling [`GeoBox`] for vector extraction, expanding to `(W + 1) x (H + 1)`
/// exact tile-corner vertices when `corner_lattice` is enabled for contours/isobands.
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) fn vector_sample_geobox(
    target_geobox: &GeoBox,
    mode: VectorExtractMode,
    corner_lattice: bool,
) -> Result<GeoBox, TilerError> {
    let bbox = crate::plan::grid::ValidatedGrid::try_new(target_geobox)?
        .require_axis_aligned("vector extraction")?;
    let (w, h) = (target_geobox.width, target_geobox.height);
    let (out_bbox, out_w, out_h) = if corner_lattice && mode != VectorExtractMode::Polygonize {
        let w_verts = w
            .checked_add(1)
            .ok_or_else(|| TilerError::BadRequest("corner_lattice width overflow".into()))?;
        let h_verts = h
            .checked_add(1)
            .ok_or_else(|| TilerError::BadRequest("corner_lattice height overflow".into()))?;
        let (dx, dy) = (
            (bbox[2] - bbox[0]) / f64::from(w),
            (bbox[3] - bbox[1]) / f64::from(h),
        );
        (
            [
                bbox[0] - 0.5 * dx,
                bbox[1] - 0.5 * dy,
                bbox[2] + 0.5 * dx,
                bbox[3] + 0.5 * dy,
            ],
            w_verts,
            h_verts,
        )
    } else {
        (bbox, w, h)
    };
    GeoBox::from_bbox(out_bbox, target_geobox.crs.clone(), out_w, out_h).map_err(TilerError::from)
}

/// Parameters for [`encode_vector_grid`].
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct EncodeVectorGridParams<'a> {
    pub(crate) target_geobox: &'a GeoBox,
    pub(crate) clip_bbox: [f64; 4],
    pub(crate) grid_w: u32,
    pub(crate) grid_h: u32,
    pub(crate) mode: VectorExtractMode,
    pub(crate) spec: &'a ContourExtractSpec,
    pub(crate) mvt_buffer: i32,
    pub(crate) corner_lattice: bool,
    pub(crate) format: &'a TilerOutputFormat,
    pub(crate) geojson_crs: Option<&'a CrsModel>,
}

/// Build a [`ContourGrid`] from sampled scalar values and encode it as MVT or GeoJSON.
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) fn encode_vector_grid(
    grid_vals: impl Into<ScalarGridValues>,
    params: &EncodeVectorGridParams<'_>,
) -> Result<EncodedOutput, TilerError> {
    let EncodeVectorGridParams {
        target_geobox,
        clip_bbox,
        grid_w,
        grid_h,
        mode,
        spec,
        mvt_buffer,
        corner_lattice,
        format,
        geojson_crs,
    } = *params;
    let grid_bbox = target_geobox.bounds();
    let (w, h) = (grid_w as usize, grid_h as usize);
    let grid = if mode == VectorExtractMode::Polygonize {
        ContourGrid::from_pixel_classes_values(grid_bbox, w, h, grid_vals)
    } else if corner_lattice {
        ContourGrid::from_vertex_corners_values(grid_bbox, w, h, grid_vals)
    } else {
        ContourGrid::from_pixel_centers_values(grid_bbox, w, h, grid_vals)
    }
    .map_err(TilerError::BadRequest)?;
    let vfmt = match format {
        TilerOutputFormat::Mvt => VectorTileFormat::Mvt,
        TilerOutputFormat::GeoJson => VectorTileFormat::GeoJson,
        _ => {
            return Err(TilerError::BadRequest(
                "vector style requires MVT or GeoJSON output format".into(),
            ));
        }
    };
    let bytes = encode_vector_grid_bytes(
        &grid,
        clip_bbox,
        &target_geobox.crs,
        geojson_crs.unwrap_or(&CrsModel::WGS84),
        mode,
        spec,
        mvt_buffer,
        vfmt,
    )?;
    Ok(EncodedOutput {
        bytes: bytes.into(),
        content_type: format.content_type(),
        path: RenderPath::FusedCpu,
    })
}

fn clamp_spec_range(data_min: f64, data_max: f64, spec: &ContourExtractSpec) -> Option<(f64, f64)> {
    if !data_min.is_finite() || !data_max.is_finite() {
        return None;
    }
    let lo = spec.minz.map_or(data_min, |m| m.max(data_min));
    let hi = spec.maxz.map_or(data_max, |m| m.min(data_max));
    (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
}

/// Use the same representative for counting bands and emitting their breaks.
/// Decimal cleanup must preserve both precise increments and exact product bounds.
fn contour_lattice(inc: f64, lo: f64, hi: f64) -> impl Fn(i64) -> f64 {
    let rounded = |v: f64| format!("{v:.14e}").parse::<f64>().unwrap_or(v);
    let decimal = rounded(inc) == inc;
    move |k| {
        let raw = (k as f64) * inc;
        // An exact product (including binary fractional increments) needs no cleanup.
        if !decimal || raw == lo || raw == hi || (k as f64).mul_add(inc, -raw) == 0.0 {
            return raw;
        }
        // Suppress multiplication noise (3 * 0.1), but never shift multiple
        // steps at large offsets or move an in-range level outside the grid.
        let clean = rounded(raw);
        if (raw.next_down()..=raw.next_up()).contains(&clean)
            && (clean - raw).abs() <= inc * 1e-3
            && (!(lo..=hi).contains(&raw) || (lo..=hi).contains(&clean))
        {
            clean
        } else {
            raw
        }
    }
}

/// Resolve discrete contour elevations clamped strictly to the grid's finite `[data_min, data_max]`,
/// enforcing the `spec.effective_max_levels()` (`<= 256`) DoS cap before marching squares executes.
pub fn resolve_contour_levels(
    data_min: f64,
    data_max: f64,
    spec: &ContourExtractSpec,
) -> Result<Vec<f64>, TilerError> {
    let Some((lo, hi)) = clamp_spec_range(data_min, data_max, spec) else {
        return Ok(Vec::new());
    };
    let inc = spec.increment;
    let max_levels = spec.effective_max_levels();
    let est_levels = ((hi - lo) / inc).floor() + 1.0;
    if !est_levels.is_finite() || est_levels > (max_levels as f64) + 1.0 {
        return Err(TilerError::BadRequest(format!(
            "requested contour range ({hi:.4} - {lo:.4}) / {inc} (~{est_levels:.0} levels) exceeds maximum {max_levels} contour levels"
        )));
    }

    // Division can put an exact product on either side of an integer. Include
    // the neighbouring candidates, then check the actual products against the
    // bounds. Above 2^53 several indices can denote the same elevation.
    let k_start = (lo / inc).next_down().round() as i64;
    let k_end = (hi / inc).next_up().round() as i64;
    let multiple = contour_lattice(inc, lo, hi);
    let mut levels = Vec::new();
    for k in k_start..=k_end {
        let level = multiple(k);
        if (lo..=hi).contains(&level) && levels.last() != Some(&level) {
            levels.push(level);
        }
    }
    let count = levels.len();
    if count > max_levels {
        return Err(TilerError::BadRequest(format!(
            "requested contour range ({hi:.4} - {lo:.4}) / {inc} ({count} levels) exceeds maximum {max_levels} contour levels"
        )));
    }
    Ok(levels)
}

#[inline]
fn unwrap_lon_continuously(lon: f64, prev_lon: f64) -> f64 {
    if !lon.is_finite() || !prev_lon.is_finite() {
        return lon;
    }
    let delta = lon - prev_lon;
    if !delta.is_finite() {
        return prev_lon;
    }
    if (-180.0..=180.0).contains(&delta) {
        return lon;
    }
    let wrapped = (delta + 180.0).rem_euclid(360.0) - 180.0;
    if !wrapped.is_finite() {
        return prev_lon;
    }
    prev_lon + wrapped
}

#[inline]
fn reproject_xy(src: &CrsModel, dst: &CrsModel, p: [f64; 2]) -> Option<[f64; 2]> {
    if !p[0].is_finite() || !p[1].is_finite() {
        return None;
    }
    if (src.is_wgs84_degrees() && dst.is_wgs84_degrees())
        || (src.is_web_mercator() && dst.is_web_mercator())
    {
        return Some(p);
    }
    let (lon, lat) = if src.is_wgs84_degrees() {
        (p[0], p[1])
    } else {
        src.to_lonlat_deg_raw(p[0], p[1])
    };
    if !lon.is_finite() || !lat.is_finite() {
        return None;
    }
    if dst.is_wgs84_degrees() {
        Some([lon, lat])
    } else if *dst == CrsModel::WEB_MERCATOR {
        let (mx, my) = cogzilla_proj::lonlat_deg_to_mercator(lon, lat);
        (mx.is_finite() && my.is_finite()).then_some([mx, my])
    } else {
        let (dx, dy) = dst.from_lonlat_deg_raw(lon, lat);
        (dx.is_finite() && dy.is_finite()).then_some([dx, dy])
    }
}

/// Resolve strictly increasing break thresholds for filled `isobands`, clamping `[minz, maxz]`
/// to `[data_min, data_max]` and enforcing the `<= MAX_CONTOUR_LEVELS` band cap before marching.
pub fn resolve_isoband_breaks(
    data_min: f64,
    data_max: f64,
    spec: &ContourExtractSpec,
) -> Result<Vec<f64>, TilerError> {
    let Some((lo, hi)) = clamp_spec_range(data_min, data_max, spec) else {
        return Ok(Vec::new());
    };
    let inc = spec.increment;
    let max_levels = spec.effective_max_levels();
    let est_bands = ((hi - lo) / inc).ceil() + 1.0;
    if !est_bands.is_finite() || est_bands > (max_levels as f64) + 2.0 {
        return Err(TilerError::BadRequest(format!(
            "requested isoband range ({hi:.4} - {lo:.4}) / {inc} (~{est_bands:.0} bands) exceeds maximum {max_levels} bands"
        )));
    }

    // Keep interior breaks on the contour lattice. Only unbounded edges
    // may extend to the surrounding multiple beyond the sampled range.
    // Compare the nearest cleaned multiple before stepping outward, since
    // division can land just across an integer (e.g. 0.3 / 0.1).
    let multiple = contour_lattice(inc, lo, hi);
    let mut k_start = (lo / inc).round() as i64;
    let mut k_end = (hi / inc).round() as i64;
    if multiple(k_start) > lo {
        k_start = k_start.saturating_sub(1);
    }
    // Bands are half-open `[lo, hi)`, so a data maximum on a break needs one
    // more multiple unless `maxz` caps the top edge there.
    let top = multiple(k_end);
    if top < hi || (top == hi && spec.maxz.is_none_or(|maxz| maxz > hi)) {
        k_end = k_end.saturating_add(1);
    }
    // A flat grid on a break belongs to the band above it.
    if k_end <= k_start {
        k_end = k_start.saturating_add(1);
    }
    let band_count = k_end.abs_diff(k_start) as usize;
    if band_count > max_levels {
        return Err(TilerError::BadRequest(format!(
            "requested isoband range ({hi:.4} - {lo:.4}) / {inc} ({band_count} bands) exceeds maximum {max_levels} bands"
        )));
    }

    let mut breaks = Vec::with_capacity(band_count + 1);
    for k in k_start..=k_end {
        let level = multiple(k)
            .max(spec.minz.unwrap_or(f64::NEG_INFINITY))
            .min(spec.maxz.unwrap_or(f64::INFINITY));
        if breaks.last() != Some(&level) {
            breaks.push(level);
        }
    }
    if breaks.len() < 2 {
        breaks.clear();
    }
    Ok(breaks)
}

/// Validate `spec` and encode `grid` to either GeoJSON or MVT bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_vector_grid_bytes(
    grid: &ContourGrid,
    clip_bbox: [f64; 4],
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
    mvt_buffer: i32,
    fmt: VectorTileFormat,
) -> Result<Vec<u8>, TilerError> {
    spec.validate()?;
    match fmt {
        VectorTileFormat::Mvt => extract_vector_mvt(grid, clip_bbox, mode, spec, mvt_buffer),
        VectorTileFormat::GeoJson => extract_vector_geojson(grid, grid_crs, dst_crs, mode, spec),
    }
}

#[inline]
fn reproject_chain(
    pts: &[[f64; 2]],
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    is_dst_geo: bool,
    mut prev_lon: Option<f64>,
) -> Vec<[f64; 2]> {
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &pt in pts {
        let Some(mut rp) = reproject_xy(grid_crs, dst_crs, pt) else {
            continue;
        };
        if is_dst_geo {
            if let Some(prev) = prev_lon {
                rp[0] = unwrap_lon_continuously(rp[0], prev);
            } else if let Some(nlon) = normalize_geographic_lon(rp[0]) {
                rp[0] = nlon;
            }
            prev_lon = Some(rp[0]);
        }
        coords.push(rp);
    }
    coords
}

fn serialize_geojson_fc(features: Vec<serde_json::Value>) -> Result<Vec<u8>, TilerError> {
    let bytes = serde_json::to_vec(&serde_json::json!({
        "type": "FeatureCollection",
        "features": features,
    }))
    .map_err(|e| TilerError::BadRequest(format!("failed to serialize vector GeoJSON: {e}")))?;

    if bytes.len() > MAX_CONTOUR_OUTPUT_BYTES {
        return Err(TilerError::BadRequest(format!(
            "vector GeoJSON output size ({} bytes) exceeds cap ({MAX_CONTOUR_OUTPUT_BYTES} bytes); increase increment or reduce bbox/max_size",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Run marching squares on `grid` (`grid_crs`), transform contour polylines into `dst_crs`
/// (default `EPSG:4326` per RFC 7946), and serialize a GeoJSON `FeatureCollection` of
/// `MultiLineString` features (`properties.elevation = z`), omitting empty levels.
pub fn extract_contours_geojson(
    grid: &ContourGrid,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    spec: &ContourExtractSpec,
) -> Result<Vec<u8>, TilerError> {
    let empty_fc = || br#"{"type":"FeatureCollection","features":[]}"#.to_vec();

    let Some((data_min, data_max)) = grid.finite_min_max() else {
        return Ok(empty_fc());
    };
    let levels = resolve_contour_levels(data_min, data_max, spec)?;
    if levels.is_empty() {
        return Ok(empty_fc());
    }

    let extracted = grid.try_contours(&levels, MAX_CONTOUR_VERTICES)?;
    if extracted.is_empty() {
        return Ok(empty_fc());
    }

    let is_dst_geo = dst_crs.is_wgs84_degrees();
    let mut features = Vec::with_capacity(extracted.len());
    for lvl in extracted {
        let mut out_lines = Vec::with_capacity(lvl.lines.len());
        for line in lvl.lines {
            if line.len() < 2 {
                continue;
            }
            let coords = reproject_chain(&line, grid_crs, dst_crs, is_dst_geo, None);
            if coords.len() >= 2 {
                out_lines.push(coords);
            }
        }
        if !out_lines.is_empty() {
            features.push(serde_json::json!({
                "type": "Feature",
                "geometry": {
                    "type": "MultiLineString",
                    "coordinates": out_lines,
                },
                "properties": {
                    "elevation": lvl.level,
                }
            }));
        }
    }

    serialize_geojson_fc(features)
}

fn lon_range(ring: &[[f64; 2]]) -> (f64, f64) {
    ring.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), p| {
            (min.min(p[0]), max.max(p[0]))
        })
}

/// Move a hole that left its unwrapped shell by one turn back inside it.
fn shift_hole_into_shell(hole: &mut [[f64; 2]], (min, max): (f64, f64)) {
    let (h_min, h_max) = lon_range(hole);
    if h_min >= min && h_max <= max {
        return;
    }
    if let Some(turn) = [360.0, -360.0]
        .into_iter()
        .find(|turn| h_min + turn >= min && h_max + turn <= max)
    {
        hole.iter_mut().for_each(|p| p[0] += turn);
    }
}

fn reproject_polygons_geojson(
    polygons: Vec<Vec<Vec<[f64; 2]>>>,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    is_dst_geo: bool,
) -> Vec<Vec<Vec<[f64; 2]>>> {
    let mut out_polys = Vec::with_capacity(polygons.len());
    for poly in polygons {
        let mut out_rings = Vec::with_capacity(poly.len());
        // Unwrapped longitude range of a geographic exterior, which anchors its holes.
        let mut shell_lons: Option<(f64, f64)> = None;
        for (ring_idx, ring) in poly.into_iter().enumerate() {
            let shell_mid = shell_lons.map(|(min, max)| 0.5 * (min + max));
            let mut coords = reproject_chain(&ring, grid_crs, dst_crs, is_dst_geo, shell_mid);
            if coords.len() < 4 {
                if ring_idx == 0 {
                    out_rings.clear();
                    break;
                }
                continue;
            }
            if coords.first() != coords.last() {
                coords.push(coords[0]);
            }
            if ring_idx == 0 {
                shell_lons = is_dst_geo.then(|| lon_range(&coords));
            } else if let Some(shell) = shell_lons {
                shift_hole_into_shell(&mut coords, shell);
            }
            orient_ring_y_up(&mut coords, ring_idx == 0);
            out_rings.push(coords);
        }
        if !out_rings.is_empty() {
            out_polys.push(out_rings);
        }
    }
    out_polys
}

/// Extract GeoJSON `FeatureCollection` for `contours`, `isobands`, or `polygonize`
/// with RFC 7946 §3.1.6 CCW-exterior / CW-hole polygon ring winding in `dst_crs`.
pub fn extract_vector_geojson(
    grid: &ContourGrid,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
) -> Result<Vec<u8>, TilerError> {
    if mode == VectorExtractMode::Contours {
        return extract_contours_geojson(grid, grid_crs, dst_crs, spec);
    }
    let empty_fc = || br#"{"type":"FeatureCollection","features":[]}"#.to_vec();
    let is_dst_geo = dst_crs.is_wgs84_degrees();
    // Adds one feature unless reprojection leaves no polygon.
    let push_feature = |features: &mut Vec<_>, polygons: Vec<_>, properties: &dyn Fn() -> _| {
        let polygons = polygons.into_iter().map(polygon_rings).collect();
        let coords = reproject_polygons_geojson(polygons, grid_crs, dst_crs, is_dst_geo);
        if !coords.is_empty() {
            let mut feature = serde_json::json!({
                "type": "Feature",
                "geometry": { "type": "MultiPolygon", "coordinates": coords },
            });
            feature["properties"] = properties();
            features.push(feature);
        }
    };

    match mode {
        VectorExtractMode::Contours => unreachable!(),
        VectorExtractMode::Isobands => {
            let Some((data_min, data_max)) = grid.finite_min_max() else {
                return Ok(empty_fc());
            };
            let breaks = resolve_isoband_breaks(data_min, data_max, spec)?;
            if breaks.len() < 2 {
                return Ok(empty_fc());
            }
            let bands = grid.try_isobands(&breaks, MAX_CONTOUR_VERTICES)?;
            let mut features = Vec::with_capacity(bands.len());
            for band in bands {
                push_feature(&mut features, band.polygons, &|| {
                    serde_json::json!({
                        "min_elevation": band.lower,
                        "max_elevation": band.upper,
                    })
                });
            }
            serialize_geojson_fc(features)
        }
        VectorExtractMode::Polygonize => {
            let classes = grid.try_polygonize(MAX_CONTOUR_VERTICES)?;
            let mut features = Vec::with_capacity(classes.len());
            for cls in classes {
                push_feature(
                    &mut features,
                    cls.polygons,
                    &|| serde_json::json!({ "value": cls.class, "class": cls.class }),
                );
            }
            serialize_geojson_fc(features)
        }
    }
}

/// Extract an MVT 2.1 protobuf vector tile directly from quantized `0..=extent` coordinates
/// mapped over `unbuffered_tile_bounds` (with zero `serde_json::Value` allocation).
pub fn extract_vector_mvt(
    grid: &ContourGrid,
    unbuffered_tile_bounds: [f64; 4],
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
    buffer: i32,
) -> Result<Vec<u8>, TilerError> {
    let extent = mvt::DEFAULT_EXTENT;
    let buffer = u32::try_from(buffer.max(0)).unwrap_or(0);
    let mut layer = MvtLayer::with_extent(mode.as_str(), extent, buffer)
        .map_err(|e| TilerError::BadRequest(format!("invalid MVT layer: {e}")))?;

    if let Some((data_min, data_max)) = grid.finite_min_max() {
        let mut world = layer
            .in_world(unbuffered_tile_bounds)
            .map_err(|e| TilerError::BadRequest(format!("invalid MVT tile bounds: {e}")))?;
        match mode {
            VectorExtractMode::Contours => {
                let levels = resolve_contour_levels(data_min, data_max, spec)?;
                if !levels.is_empty() {
                    let extracted = grid.try_contours(&levels, MAX_CONTOUR_VERTICES)?;
                    for (idx, lvl) in extracted.into_iter().enumerate() {
                        if !lvl.lines.is_empty() {
                            world.push(
                                Some((idx + 1) as u64),
                                &lvl,
                                [("elevation", MvtValue::Double(lvl.level))],
                            );
                        }
                    }
                }
            }
            VectorExtractMode::Isobands => {
                let breaks = resolve_isoband_breaks(data_min, data_max, spec)?;
                if breaks.len() >= 2 {
                    let bands = grid.try_isobands(&breaks, MAX_CONTOUR_VERTICES)?;
                    for (idx, band) in bands.into_iter().enumerate() {
                        if !band.polygons.is_empty() {
                            world.push(
                                Some((idx + 1) as u64),
                                &band,
                                [
                                    ("min_elevation", MvtValue::Double(band.lower)),
                                    ("max_elevation", MvtValue::Double(band.upper)),
                                ],
                            );
                        }
                    }
                }
            }
            VectorExtractMode::Polygonize => {
                let classes = grid.try_polygonize(MAX_CONTOUR_VERTICES)?;
                for (idx, cls) in classes.into_iter().enumerate() {
                    if !cls.polygons.is_empty() {
                        let mvt_val = MvtValue::from(cls.class);
                        world.push(
                            Some((idx + 1) as u64),
                            &cls,
                            [("value", mvt_val.clone()), ("class", mvt_val)],
                        );
                    }
                }
            }
        }
    }

    let bytes = mvt::encode_tile(&[layer])
        .map_err(|e| TilerError::BadRequest(format!("failed to encode MVT tile: {e}")))?;
    if bytes.len() > MAX_CONTOUR_OUTPUT_BYTES {
        return Err(TilerError::BadRequest(format!(
            "MVT vector tile size ({} bytes) exceeds cap ({MAX_CONTOUR_OUTPUT_BYTES} bytes); increase increment or reduce bbox/max_size",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Compute expanded `render_bbox_with_request` rectangle `(bbox', n + 1)` so GDAL `(col + 0.5, row + 0.5)`
/// sample centers land exactly on the tile's outer corners `[minx, maxx] x [miny, maxy]` (#734).
pub fn expanded_corner_bbox(tile_bounds: [f64; 4], n_cells: u32) -> ([f64; 4], u32) {
    let n = n_cells.max(2);
    let dx = (tile_bounds[2] - tile_bounds[0]) / (n as f64);
    let dy = (tile_bounds[3] - tile_bounds[1]) / (n as f64);
    (
        [
            tile_bounds[0] - 0.5 * dx,
            tile_bounds[1] - 0.5 * dy,
            tile_bounds[2] + 0.5 * dx,
            tile_bounds[3] + 0.5 * dy,
        ],
        n + 1,
    )
}

/// Parameters for [`sample_cog_scalar_grid_with_ortho`].
#[derive(Debug, Clone, Copy)]
pub struct CogScalarGridRequest<'a> {
    /// Output bounding box in `grid_crs`.
    pub render_bbox: [f64; 4],
    /// Coordinate reference system of the output grid.
    pub grid_crs: &'a CrsModel,
    /// Output grid width in pixels.
    pub width: u32,
    /// Output grid height in pixels.
    pub height: u32,
    /// Single-band or scalar expression specification.
    pub bands: &'a RenderStyle,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Orthorectification options.
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Sample a single-band scalar grid from COG/STAC datasets, preserving native `f32` samples
/// without widening to `f64` unless a wide COG band or pointwise expression requires it.
pub async fn sample_cog_scalar_values_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &CogScalarGridRequest<'_>,
) -> Result<ScalarGridValues, TilerError> {
    let CogScalarGridRequest {
        render_bbox,
        grid_crs,
        width,
        height,
        bands,
        resample,
        nodata_override,
        unscale,
        ortho,
    } = *req;
    if cogs.is_empty() {
        return Err(TilerError::NotFound("no COG dataset provided".into()));
    }
    let w = width as usize;
    let h = height as usize;
    let expected_len = w.saturating_mul(h);

    let wide = cogs.len() == 1 && cogs[0].index.full_res().sample_type.needs_f64();
    if wide && let RenderStyle::SingleBand { band_1based, .. } = bands {
        let exact = ExactF64RenderRequest {
            bbox: render_bbox,
            dst_crs: grid_crs,
            native_preview: false,
            width,
            height,
            poly_mask: None,
            bands_1based: &[*band_1based],
            resample,
            nodata_override,
            unscale,
            out_kind: SampleType::Float64,
            // RawF64 keeps one plane and represents masked elevations as NaN.
            return_mask: true,
            as_raw_f64: true,
            allow_empty: true,
            ortho,
        };
        let samples = sample_exact_array_with_expr(engine, &cogs[0], &exact, None, true).await?;
        let raw = samples.encode(&exact, Some(&cogs[0].index), 1);
        return decode_scalar_grid(&raw, expected_len, true);
    }

    // Ensure single-band output from RenderStyle for contour marching.
    match bands {
        RenderStyle::SingleBand { .. }
        | RenderStyle::Spectral { .. }
        | RenderStyle::ExprVm { .. } => {}
        other => {
            return Err(TilerError::BadRequest(format!(
                "contour extraction requires a single elevation band or scalar expression (got {other:?}; specify a single band or 'expression')"
            )));
        }
    }

    let wide_expr = wide && bands.pointwise_expression().is_some();
    let raw = render_bbox_with_request(
        engine,
        cogs,
        &crate::bbox::BboxRenderRequest {
            dst_crs: grid_crs,
            resample,
            nodata_override,
            return_mask: true,
            unscale,
            fractional_average: true,
            ortho,
            ..crate::bbox::BboxRenderRequest::new(
                render_bbox,
                width,
                height,
                bands,
                if wide_expr {
                    OutputFormat::RawF64
                } else {
                    OutputFormat::RawF32
                },
            )
        },
    )
    .await?;

    decode_scalar_grid(&raw, expected_len, wide_expr)
}

fn decode_scalar_grid(
    raw: &[u8],
    pixels: usize,
    wide: bool,
) -> Result<ScalarGridValues, TilerError> {
    let expected = pixels.saturating_mul(if wide { 8 } else { 4 });
    if raw.len() != expected {
        return Err(TilerError::BadRequest(format!(
            "unexpected scalar contour grid byte length {} (expected {expected})",
            raw.len()
        )));
    }
    Ok(if wide {
        ScalarGridValues::F64(
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|&v| f64::from_le_bytes(v))
                .collect(),
        )
    } else {
        ScalarGridValues::F32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&v| f32::from_le_bytes(v))
                .collect(),
        )
    })
}

/// Sample a single-band scalar `f64` grid from COG/STAC datasets via `render_bbox_with_request`
/// (or the lossless `f64` sampler for unstyled wide-dtype single-COG inputs),
/// with explicit RPC00B height / DEM orthorectification options.
pub async fn sample_cog_scalar_grid_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &CogScalarGridRequest<'_>,
) -> Result<Vec<f64>, TilerError> {
    sample_cog_scalar_values_with_ortho(engine, cogs, req)
        .await
        .map(ScalarGridValues::into_f64_vec)
}

#[cfg(test)]
mod tests;
