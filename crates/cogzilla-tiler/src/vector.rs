//! Vector GeoJSON and Mapbox Vector Tile (.mvt / .pbf) extraction bridge over
//! `cogzilla_kernel::vector` (`march_contours`, `march_isobands`, `polygonize_grid`, and `mvt`, #734 / #788).
//!
//! Supports both:
//! - Pixel-center `+0.5` bounding-box / preview grids (`GET /{cog,stac,zarr}/contours`)
//! - Vertex-aligned `(N+1) x (N+1)` tile-corner lattices (`GET /*/tiles/{tms}/{z}/{x}/{y}.{mvt,pbf,geojson}`)
//!
//! so adjacent vector tiles match boundary crossings with zero topological gap.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::vector::{
    ContourGrid, DEFAULT_MVT_EXTENT, MvtLayer, MvtValue, encode_mvt_tile, march_contours,
    march_isobands, orient_ring_y_up, polygonize_grid,
};
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::SampleType;

use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;

use super::bbox::{
    ExactF64RenderRequest, render_crs_bbox_with_ortho, render_exact_f64_array_with_ortho,
};

pub const MAX_CONTOUR_LEVELS: usize = 256;
pub const DEFAULT_CONTOUR_INCREMENT: f64 = 35.0;
pub const DEFAULT_CONTOUR_MAX_SIZE: u32 = 512;
pub const MAX_CONTOUR_VERTICES: usize = 500_000;
pub const MAX_CONTOUR_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Output wire encoding for vector endpoints and tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorTileFormat {
    GeoJson,
    Mvt,
}

impl VectorTileFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeoJson => "geojson",
            Self::Mvt => "mvt",
        }
    }

    pub fn from_ext(ext: &str) -> Option<Self> {
        match ext.trim().to_ascii_lowercase().as_str() {
            "geojson" => Some(Self::GeoJson),
            "mvt" | "pbf" => Some(Self::Mvt),
            _ => None,
        }
    }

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

/// Vector extraction algorithm selected via `?algorithm=`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorExtractMode {
    Contours,
    Isobands,
    Polygonize,
}

impl VectorExtractMode {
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

    pub const fn layer_name(self) -> &'static str {
        match self {
            Self::Contours => "contours",
            Self::Isobands => "isobands",
            Self::Polygonize => "polygonize",
        }
    }
}

impl From<crate::plan::VectorExtractMode> for VectorExtractMode {
    #[inline]
    fn from(mode: crate::plan::VectorExtractMode) -> Self {
        match mode {
            crate::plan::VectorExtractMode::Contours => Self::Contours,
            crate::plan::VectorExtractMode::Isobands => Self::Isobands,
            crate::plan::VectorExtractMode::Polygonize => Self::Polygonize,
        }
    }
}

impl std::fmt::Display for VectorExtractMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.layer_name())
    }
}

impl std::str::FromStr for VectorExtractMode {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<crate::plan::VectorExtractMode>().map(Self::from)
    }
}

/// Validated contour extraction interval and elevation clamping parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContourExtractSpec {
    pub increment: f64,
    pub minz: Option<f64>,
    pub maxz: Option<f64>,
}

impl ContourExtractSpec {
    pub fn from_opts(
        increment: Option<f64>,
        minz: Option<f64>,
        maxz: Option<f64>,
    ) -> Result<Self, TilerError> {
        let inc = increment.unwrap_or(DEFAULT_CONTOUR_INCREMENT);
        if !inc.is_finite() || inc <= 0.0 {
            return Err(TilerError::BadRequest(format!(
                "invalid contour increment '{inc}': must be finite and > 0"
            )));
        }
        if let Some(lo) = minz
            && !lo.is_finite()
        {
            return Err(TilerError::BadRequest(format!(
                "invalid contour minz '{lo}': must be finite"
            )));
        }
        if let Some(hi) = maxz
            && !hi.is_finite()
        {
            return Err(TilerError::BadRequest(format!(
                "invalid contour maxz '{hi}': must be finite"
            )));
        }
        if let (Some(lo), Some(hi)) = (minz, maxz)
            && lo > hi
        {
            return Err(TilerError::BadRequest(format!(
                "invalid contour bounds: minz ({lo}) must be <= maxz ({hi})"
            )));
        }
        Ok(Self {
            increment: inc,
            minz,
            maxz,
        })
    }
}

/// Resolve discrete contour elevations clamped strictly to the grid's finite `[data_min, data_max]`,
/// enforcing the `<= 256` level DoS cap before marching squares executes.
pub fn resolve_contour_levels(
    data_min: f64,
    data_max: f64,
    spec: &ContourExtractSpec,
) -> Result<Vec<f64>, TilerError> {
    if !data_min.is_finite() || !data_max.is_finite() {
        return Ok(Vec::new());
    }
    let lo = spec.minz.map_or(data_min, |m| m.max(data_min));
    let hi = spec.maxz.map_or(data_max, |m| m.min(data_max));
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Ok(Vec::new());
    }
    let inc = spec.increment;
    let est_levels = ((hi - lo) / inc).floor() + 1.0;
    if !est_levels.is_finite() || est_levels > (MAX_CONTOUR_LEVELS as f64) + 1.0 {
        return Err(TilerError::BadRequest(format!(
            "requested contour range ({hi:.4} - {lo:.4}) / {inc} (~{est_levels:.0} levels) exceeds maximum {MAX_CONTOUR_LEVELS} contour levels"
        )));
    }

    let k_start = (lo / inc - 1e-9).ceil() as i64;
    let k_end = (hi / inc + 1e-9).floor() as i64;
    if k_end < k_start {
        return Ok(Vec::new());
    }
    let count = (k_end - k_start + 1) as usize;
    if count > MAX_CONTOUR_LEVELS {
        return Err(TilerError::BadRequest(format!(
            "requested contour range ({hi:.4} - {lo:.4}) / {inc} ({count} levels) exceeds maximum {MAX_CONTOUR_LEVELS} contour levels"
        )));
    }

    let mut levels = Vec::with_capacity(count);
    for k in k_start..=k_end {
        // Round tiny IEEE-754 representation tails (e.g. `3 * 0.1 = 0.30000000000000004`).
        let raw = (k as f64) * inc;
        let clean = (raw * 1e12).round() / 1e12;
        if clean >= lo - 1e-9 && clean <= hi + 1e-9 {
            levels.push(clean);
        }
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
        src.to_lonlat_deg(p[0], p[1])
    };
    if !lon.is_finite() || !lat.is_finite() {
        return None;
    }
    if dst.is_wgs84_degrees() {
        Some([lon, lat])
    } else if matches!(dst, CrsModel::Epsg3857) {
        let (mx, my) = cogzilla_proj::mercator::lonlat_deg_to_mercator(lon, lat);
        (mx.is_finite() && my.is_finite()).then_some([mx, my])
    } else {
        let (dx, dy) = dst.from_lonlat_deg(lon, lat);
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
    if !data_min.is_finite() || !data_max.is_finite() {
        return Ok(Vec::new());
    }
    let lo = spec.minz.map_or(data_min, |m| m.max(data_min));
    let hi = spec.maxz.map_or(data_max, |m| m.min(data_max));
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Ok(Vec::new());
    }
    let inc = spec.increment;
    let est_bands = ((hi - lo) / inc).ceil() + 1.0;
    if !est_bands.is_finite() || est_bands > (MAX_CONTOUR_LEVELS as f64) + 2.0 {
        return Err(TilerError::BadRequest(format!(
            "requested isoband range ({hi:.4} - {lo:.4}) / {inc} (~{est_bands:.0} bands) exceeds maximum {MAX_CONTOUR_LEVELS} bands"
        )));
    }

    let k_start = if spec.minz.is_some_and(|m| m >= data_min) {
        (lo / inc - 1e-9).ceil() as i64
    } else {
        ((lo - 1e-6 * lo.abs().max(1.0)) / inc).floor() as i64
    };
    let mut k_end = (hi / inc - 1e-9).ceil() as i64;
    if k_end <= k_start {
        k_end = k_start + 1;
    }
    let band_count = (k_end - k_start) as usize;
    if band_count > MAX_CONTOUR_LEVELS {
        return Err(TilerError::BadRequest(format!(
            "requested isoband range ({hi:.4} - {lo:.4}) / {inc} ({band_count} bands) exceeds maximum {MAX_CONTOUR_LEVELS} bands"
        )));
    }

    let mut breaks = Vec::with_capacity(band_count + 1);
    for k in k_start..=k_end {
        let raw = (k as f64) * inc;
        breaks.push((raw * 1e12).round() / 1e12);
    }
    Ok(breaks)
}

#[inline]
fn reproject_chain(
    pts: &[[f64; 2]],
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    is_dst_geo: bool,
) -> Vec<[f64; 2]> {
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    let mut prev_lon: Option<f64> = None;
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

    let extracted = march_contours(grid, &levels, MAX_CONTOUR_VERTICES)
        .map_err(TilerError::BadRequest)?;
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
            let coords = reproject_chain(&line, grid_crs, dst_crs, is_dst_geo);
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
                    "elevation": lvl.elevation,
                }
            }));
        }
    }

    serialize_geojson_fc(features)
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
        for (ring_idx, ring) in poly.into_iter().enumerate() {
            let mut coords = reproject_chain(&ring, grid_crs, dst_crs, is_dst_geo);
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
            let bands = march_isobands(grid, &breaks, MAX_CONTOUR_VERTICES)
                .map_err(TilerError::BadRequest)?;
            let mut features = Vec::with_capacity(bands.len());
            for band in bands {
                let coords =
                    reproject_polygons_geojson(band.polygons, grid_crs, dst_crs, is_dst_geo);
                if !coords.is_empty() {
                    features.push(serde_json::json!({
                        "type": "Feature",
                        "geometry": {
                            "type": "MultiPolygon",
                            "coordinates": coords,
                        },
                        "properties": {
                            "min_elevation": band.min_elevation,
                            "max_elevation": band.max_elevation,
                        }
                    }));
                }
            }
            serialize_geojson_fc(features)
        }
        VectorExtractMode::Polygonize => {
            let classes = polygonize_grid(grid, MAX_CONTOUR_VERTICES)
                .map_err(TilerError::BadRequest)?;
            let mut features = Vec::with_capacity(classes.len());
            for cls in classes {
                let coords =
                    reproject_polygons_geojson(cls.polygons, grid_crs, dst_crs, is_dst_geo);
                if !coords.is_empty() {
                    features.push(serde_json::json!({
                        "type": "Feature",
                        "geometry": {
                            "type": "MultiPolygon",
                            "coordinates": coords,
                        },
                        "properties": {
                            "value": cls.value,
                            "class": cls.value,
                        }
                    }));
                }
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
    let extent = DEFAULT_MVT_EXTENT;
    let span_x = (unbuffered_tile_bounds[2] - unbuffered_tile_bounds[0]).max(1e-30);
    let span_y = (unbuffered_tile_bounds[3] - unbuffered_tile_bounds[1]).max(1e-30);
    let ext_f = f64::from(extent);
    let to_tile = |p: [f64; 2]| -> [f64; 2] {
        [
            (p[0] - unbuffered_tile_bounds[0]) / span_x * ext_f,
            (unbuffered_tile_bounds[3] - p[1]) / span_y * ext_f,
        ]
    };

    let mut layer = MvtLayer::new(mode.layer_name(), extent);

    if let Some((data_min, data_max)) = grid.finite_min_max() {
        match mode {
            VectorExtractMode::Contours => {
                let levels = resolve_contour_levels(data_min, data_max, spec)?;
                if !levels.is_empty() {
                    let extracted = march_contours(grid, &levels, MAX_CONTOUR_VERTICES)
                        .map_err(TilerError::BadRequest)?;
                    for (idx, lvl) in extracted.into_iter().enumerate() {
                        let tile_lines: Vec<Vec<[f64; 2]>> = lvl
                            .lines
                            .into_iter()
                            .filter(|l| l.len() >= 2)
                            .map(|l| l.into_iter().map(to_tile).collect())
                            .collect();
                        if !tile_lines.is_empty() {
                            layer.add_lines_clipped(
                                Some((idx + 1) as u64),
                                &tile_lines,
                                buffer,
                                &[("elevation", MvtValue::Double(lvl.elevation))],
                            );
                        }
                    }
                }
            }
            VectorExtractMode::Isobands => {
                let breaks = resolve_isoband_breaks(data_min, data_max, spec)?;
                if breaks.len() >= 2 {
                    let bands = march_isobands(grid, &breaks, MAX_CONTOUR_VERTICES)
                        .map_err(TilerError::BadRequest)?;
                    for (idx, band) in bands.into_iter().enumerate() {
                        let tile_polys: Vec<Vec<Vec<[f64; 2]>>> = band
                            .polygons
                            .into_iter()
                            .map(|poly| {
                                poly.into_iter()
                                    .map(|ring| ring.into_iter().map(to_tile).collect())
                                    .collect()
                            })
                            .collect();
                        if !tile_polys.is_empty() {
                            layer.add_polygons_clipped(
                                Some((idx + 1) as u64),
                                &tile_polys,
                                buffer,
                                &[
                                    ("min_elevation", MvtValue::Double(band.min_elevation)),
                                    ("max_elevation", MvtValue::Double(band.max_elevation)),
                                ],
                            );
                        }
                    }
                }
            }
            VectorExtractMode::Polygonize => {
                let classes = polygonize_grid(grid, MAX_CONTOUR_VERTICES)
                    .map_err(TilerError::BadRequest)?;
                for (idx, cls) in classes.into_iter().enumerate() {
                    let tile_polys: Vec<Vec<Vec<[f64; 2]>>> = cls
                        .polygons
                        .into_iter()
                        .map(|poly| {
                            poly.into_iter()
                                .map(|ring| ring.into_iter().map(to_tile).collect())
                                .collect()
                        })
                        .collect();
                    if !tile_polys.is_empty() {
                        let mvt_val = if cls.value >= 0 {
                            MvtValue::Int(cls.value)
                        } else {
                            MvtValue::Sint(cls.value)
                        };
                        layer.add_polygons_clipped(
                            Some((idx + 1) as u64),
                            &tile_polys,
                            buffer,
                            &[("value", mvt_val.clone()), ("class", mvt_val)],
                        );
                    }
                }
            }
        }
    }

    let bytes = encode_mvt_tile(&[layer]);
    if bytes.len() > MAX_CONTOUR_OUTPUT_BYTES {
        return Err(TilerError::BadRequest(format!(
            "MVT vector tile size ({} bytes) exceeds cap ({MAX_CONTOUR_OUTPUT_BYTES} bytes); increase increment or reduce bbox/max_size",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Compute expanded `render_crs_bbox_with_ortho` rectangle `(bbox', n + 1)` so GDAL `(col + 0.5, row + 0.5)`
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
    pub bands: &'a BandRequest,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Orthorectification options.
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Sample a single-band scalar `f64` grid from COG/STAC datasets via `render_crs_bbox_with_ortho`
/// (or lossless `render_exact_f64_array_with_ortho` for unstyled wide-dtype single-COG inputs),
/// with explicit RPC00B height / DEM orthorectification options.
pub async fn sample_cog_scalar_grid_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &CogScalarGridRequest<'_>,
) -> Result<Vec<f64>, TilerError> {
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

    if cogs.len() == 1
        && let BandRequest::Single { band_1based, .. } = bands
        && cogs[0].index.full_res().sample_type.needs_f64()
    {
        let raw = render_exact_f64_array_with_ortho(
            engine,
            &cogs[0],
            &ExactF64RenderRequest {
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
                return_mask: false,
                as_raw_f64: true,
                allow_empty: true,
                ortho,
            },
        )
        .await?;
        let mut out = Vec::with_capacity(expected_len);
        for &chunk in raw.as_chunks::<8>().0 {
            out.push(f64::from_le_bytes(chunk));
        }
        return Ok(out);
    }

    // Ensure single-band output from BandRequest for contour marching.
    match bands {
        BandRequest::Single { .. }
        | BandRequest::Spectral { .. }
        | BandRequest::CustomExpr { .. } => {}
        other => {
            return Err(TilerError::BadRequest(format!(
                "contour extraction requires a single elevation band or scalar expression (got {other:?}; specify a single band or 'expression')"
            )));
        }
    }

    let raw = render_crs_bbox_with_ortho(
        engine,
        cogs,
        &crate::bbox::BboxBandRenderRequest {
            bbox: render_bbox,
            dst_crs: grid_crs,
            native_preview: false,
            width,
            height,
            poly_mask: None,
            bands,
            resample,
            format: OutputFormat::RawF32,
            nodata_override,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale,
            ortho,
        },
    )
    .await?;

    if raw.len() != expected_len * 4 {
        return Err(TilerError::BadRequest(format!(
            "unexpected scalar contour grid byte length {} (expected {})",
            raw.len(),
            expected_len * 4
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk) as f64);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_levels_clamps_before_256_check_and_rejects_tiny_increment() {
        let spec_ok = ContourExtractSpec::from_opts(Some(10.0), None, None).unwrap();
        let lvls = resolve_contour_levels(1005.0, 1055.0, &spec_ok).unwrap();
        assert_eq!(lvls, vec![1010.0, 1020.0, 1030.0, 1040.0, 1050.0]);

        // Unclamped default minz=-12000..maxz=8000 wouldn't cause false 400 when data spans 1005..1055!
        let lvls_clamped = resolve_contour_levels(
            1005.0,
            1055.0,
            &ContourExtractSpec::from_opts(Some(1.0), Some(-12000.0), Some(8000.0)).unwrap(),
        )
        .unwrap();
        assert_eq!(lvls_clamped.len(), 51);

        // Truly excessive (>256 active levels) MUST fail fast with clear error naming range & increment
        let err = resolve_contour_levels(
            0.0,
            500.0,
            &ContourExtractSpec::from_opts(Some(1.0), None, None).unwrap(),
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
        assert!(err.to_string().contains("256"));
    }

    #[test]
    fn unwrap_lon_continuously_handles_extreme_values_in_o1() {
        // Antimeridian continuity
        assert!((unwrap_lon_continuously(179.0, -179.0) - (-181.0)).abs() < 1e-12);
        assert!((unwrap_lon_continuously(-179.0, 179.0) - 181.0).abs() < 1e-12);
        // 0..360 domain
        assert!((unwrap_lon_continuously(359.0, 1.0) - (-1.0)).abs() < 1e-12);
        // Exact boundary +/-180
        assert_eq!(unwrap_lon_continuously(180.0, 0.0), 180.0);
        assert_eq!(unwrap_lon_continuously(-180.0, 0.0), -180.0);
        // Extreme magnitudes previously hung in an infinite while loop
        for huge in [1e30, -1e30, 1e100, -1e100, f64::MAX, f64::MIN] {
            let out = unwrap_lon_continuously(huge, 0.0);
            assert!(out.is_finite() && (-180.0..=180.0).contains(&out), "huge={huge} -> {out}");
        }
        // Difference overflow (lon - prev_lon == inf)
        let diff_ovf = unwrap_lon_continuously(f64::MAX, -f64::MAX);
        assert!(diff_ovf.is_finite());
        // Non-finite inputs return immediately without hanging
        assert!(unwrap_lon_continuously(f64::NAN, 0.0).is_nan());
        assert!(unwrap_lon_continuously(f64::INFINITY, 0.0).is_infinite());
        assert_eq!(unwrap_lon_continuously(10.0, f64::NAN), 10.0);
    }

    #[test]
    fn contour_extract_spec_rejects_non_finite_minz_maxz() {
        assert!(ContourExtractSpec::from_opts(Some(10.0), Some(f64::NAN), None).is_err());
        assert!(ContourExtractSpec::from_opts(Some(10.0), None, Some(f64::INFINITY)).is_err());
        assert!(ContourExtractSpec::from_opts(Some(10.0), Some(f64::NEG_INFINITY), Some(100.0)).is_err());
        assert!(ContourExtractSpec::from_opts(Some(10.0), Some(100.0), Some(100.0)).is_ok());
    }
}
