//! Vector GeoJSON contour extraction bridge over `cogzilla_raster::march_contours` (#734).
//!
//! Supports both:
//! - Pixel-center `+0.5` bounding-box / preview grids (`GET /{cog,stac,zarr}/contours`)
//! - Vertex-aligned `(N+1) x (N+1)` tile-corner lattices (`GET /*/tiles/{tms}/{z}/{x}/{y}.geojson?algorithm=contours`)
//!
//! so adjacent vector tiles match boundary crossings with zero topological gap.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, normalize_geographic_lon};
use cogzilla_raster::{ContourGrid, SampleType, march_contours};

use crate::engine::{BandRequest, EngineError, TileEngine};

use super::bbox::{render_crs_bbox_with_ortho, render_exact_f64_array_with_ortho};

pub const MAX_CONTOUR_LEVELS: usize = 256;
pub const DEFAULT_CONTOUR_INCREMENT: f64 = 35.0;
pub const DEFAULT_CONTOUR_MAX_SIZE: u32 = 512;
pub const MAX_CONTOUR_VERTICES: usize = 500_000;
pub const MAX_CONTOUR_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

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
    ) -> Result<Self, EngineError> {
        let inc = increment.unwrap_or(DEFAULT_CONTOUR_INCREMENT);
        if !inc.is_finite() || inc <= 0.0 {
            return Err(EngineError::BadRequest(format!(
                "invalid contour increment '{inc}': must be finite and > 0"
            )));
        }
        if let (Some(lo), Some(hi)) = (minz, maxz)
            && lo > hi
        {
            return Err(EngineError::BadRequest(format!(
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
) -> Result<Vec<f64>, EngineError> {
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
        return Err(EngineError::BadRequest(format!(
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
        return Err(EngineError::BadRequest(format!(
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
    let mut w = lon;
    while w - prev_lon > 180.0 {
        w -= 360.0;
    }
    while w - prev_lon < -180.0 {
        w += 360.0;
    }
    w
}

#[inline]
fn reproject_xy(src: &CrsModel, dst: &CrsModel, p: [f64; 2]) -> Option<[f64; 2]> {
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

/// Run marching squares on `grid` (`grid_crs`), transform contour polylines into `dst_crs`
/// (default `EPSG:4326` per RFC 7946), and serialize a GeoJSON `FeatureCollection` of
/// `MultiLineString` features (`properties.elevation = z`), omitting empty levels.
pub fn extract_contours_geojson(
    grid: &ContourGrid,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    spec: &ContourExtractSpec,
) -> Result<Vec<u8>, EngineError> {
    let empty_fc = || br#"{"type":"FeatureCollection","features":[]}"#.to_vec();

    let Some((data_min, data_max)) = grid.finite_min_max() else {
        return Ok(empty_fc());
    };
    let levels = resolve_contour_levels(data_min, data_max, spec)?;
    if levels.is_empty() {
        return Ok(empty_fc());
    }

    let extracted = march_contours(grid, &levels, MAX_CONTOUR_VERTICES)
        .map_err(EngineError::BadRequest)?;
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
            let mut coords: Vec<[f64; 2]> = Vec::with_capacity(line.len());
            let mut prev_lon: Option<f64> = None;
            for pt in line {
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

    let bytes = serde_json::to_vec(&serde_json::json!({
        "type": "FeatureCollection",
        "features": features,
    }))
    .map_err(|e| EngineError::BadRequest(format!("failed to serialize contour GeoJSON: {e}")))?;

    if bytes.len() > MAX_CONTOUR_OUTPUT_BYTES {
        return Err(EngineError::BadRequest(format!(
            "contour GeoJSON output size ({} bytes) exceeds cap ({MAX_CONTOUR_OUTPUT_BYTES} bytes); increase increment or reduce bbox/max_size",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Compute expanded `render_crs_bbox` rectangle `(bbox', n + 1)` so GDAL `(col + 0.5, row + 0.5)`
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

/// Sample a single-band scalar `f64` grid from COG/STAC datasets via `render_crs_bbox` (or lossless
/// `render_exact_f64_array` for unstyled wide-dtype single-COG inputs).
#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_scalar_grid(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    render_bbox: [f64; 4],
    grid_crs: &CrsModel,
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
) -> Result<Vec<f64>, EngineError> {
    sample_cog_scalar_grid_with_ortho(
        engine,
        cogs,
        render_bbox,
        grid_crs,
        width,
        height,
        bands,
        resample,
        nodata_override,
        unscale,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
}

/// [`sample_cog_scalar_grid`] with explicit RPC00B height / DEM orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn sample_cog_scalar_grid_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    render_bbox: [f64; 4],
    grid_crs: &CrsModel,
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Vec<f64>, EngineError> {
    if cogs.is_empty() {
        return Err(EngineError::NotFound("no COG dataset provided".into()));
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
            render_bbox,
            grid_crs,
            false,
            width,
            height,
            None,
            &[*band_1based],
            resample,
            nodata_override,
            unscale,
            SampleType::Float64,
            false,
            true,
            true,
            ortho,
        )
        .await?;
        let mut out = Vec::with_capacity(expected_len);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        return Ok(out);
    }

    // Ensure single-band output from BandRequest for contour marching.
    match bands {
        BandRequest::Single { .. }
        | BandRequest::Spectral { .. }
        | BandRequest::CustomExpr { .. } => {}
        other => {
            return Err(EngineError::BadRequest(format!(
                "contour extraction requires a single elevation band or scalar expression (got {other:?}; pass ?bidx=1 or ?expression=)"
            )));
        }
    }

    let raw = render_crs_bbox_with_ortho(
        engine,
        cogs,
        render_bbox,
        grid_crs,
        width,
        height,
        None,
        bands,
        resample,
        OutputFormat::RawF32,
        nodata_override,
        None,
        None,
        true,
        unscale,
        ortho,
    )
    .await?;

    if raw.len() != expected_len * 4 {
        return Err(EngineError::BadRequest(format!(
            "unexpected scalar contour grid byte length {} (expected {})",
            raw.len(),
            expected_len * 4
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()) as f64);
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
        assert!(matches!(err, EngineError::BadRequest(_)));
        assert!(err.to_string().contains("256"));
    }
}
