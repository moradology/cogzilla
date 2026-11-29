//! Geodesic viewshed planning, dataset-bounds/block-cap validation, CPU/GPU execution,
//! optional output reprojection, and raster/GeoJSON formatting (#793).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, CustomColormap, OutputFormat, encode_npy_typed};
use cogzilla_proj::{
    CrsModel, Ellipsoid, LambertAzimuthalEqualArea, geodesic_circle_wgs84_bbox,
    normalize_geographic_lon,
};
use cogzilla_raster::{
    ContourGrid, DEFAULT_MAX_CONTOUR_VERTICES, DEFAULT_REFRACTION_K, SampleType, ViewshedError,
    ViewshedMode, ViewshedOutput, ViewshedParams, compute_viewshed, contours_to_multipolygon,
    ring_signed_area,
};
use serde_json::Value;

use crate::engine::{EngineError, TileEngine};
use crate::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, encode_geotiff_f32,
    write_geotiff,
};
use crate::http::geo::{normalize_render_bbox, reproject_wgs84_bounds};
use crate::stats::contours::MAX_CONTOUR_OUTPUT_BYTES;
use crate::stats::{encode_rgba_output, extract_geojson_crs};

pub const DEFAULT_VIEWSHED_MAX_RADIUS_M: f64 = 50_000.0;
pub const MAX_VIEWSHED_RADIUS_M: f64 = 200_000.0;
pub const DEFAULT_VIEWSHED_OBSERVER_HEIGHT_M: f64 = 2.0;
pub const DEFAULT_VIEWSHED_MAX_SIZE: u32 = 1024;
pub const MAX_VIEWSHED_GRID_DIM: u32 = 4096;

/// Supported output encodings for `POST /*/viewshed[.{ext}]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewshedFormat {
    Png,
    Webp,
    Tif,
    Npy,
    GeoJson,
}

impl ViewshedFormat {
    pub fn parse(ext: &str) -> Result<Self, EngineError> {
        match ext.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "webp" => Ok(Self::Webp),
            "tif" | "tiff" => Ok(Self::Tif),
            "npy" => Ok(Self::Npy),
            "geojson" => Ok(Self::GeoJson),
            other => Err(EngineError::BadRequest(format!(
                "unsupported viewshed output format '{other}' (expected png, webp, tif, npy, or geojson)"
            ))),
        }
    }

    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
            Self::Tif => "image/tiff; application=geotiff",
            Self::Npy => "application/x-binary",
            Self::GeoJson => "application/geo+json",
        }
    }
}

/// Validated `POST /*/viewshed` request parameters.
#[derive(Debug, Clone)]
pub struct ViewshedRequest {
    pub obs_lon: f64,
    pub obs_lat: f64,
    pub observer_height_m: f64,
    pub target_height_m: f64,
    pub observer_elevation_m: Option<f64>,
    pub max_radius_m: f64,
    pub azimuth_range: Option<[f64; 2]>,
    pub refraction_k: f64,
    pub mode: ViewshedMode,
    pub width: u32,
    pub height: u32,
    pub format: ViewshedFormat,
}

/// Observer-centered isotropic local metric LAEA calculation grid.
#[derive(Debug, Clone)]
pub struct ViewshedGridSpec {
    pub laea_crs: CrsModel,
    pub laea_bbox: [f64; 4],
    pub wgs84_circle_bbox: [f64; 4],
    pub width: usize,
    pub height: usize,
    pub obs_col: usize,
    pub obs_row: usize,
    pub step_m: f64,
    pub gaussian_radius_m: f64,
}

impl ViewshedGridSpec {
    pub fn build(req: &ViewshedRequest) -> Self {
        let w = (req.width as usize).clamp(3, MAX_VIEWSHED_GRID_DIM as usize);
        let h = (req.height as usize).clamp(3, MAX_VIEWSHED_GRID_DIM as usize);
        let ox = w / 2;
        let oy = h / 2;
        let span_px = ox.min(oy).min(w - 1 - ox).min(h - 1 - oy).max(1);
        let step_m = req.max_radius_m / (span_px as f64);
        let minx = -((ox as f64) + 0.5) * step_m;
        let maxx = minx + (w as f64) * step_m;
        let maxy = ((oy as f64) + 0.5) * step_m;
        let miny = maxy - (h as f64) * step_m;
        let laea = LambertAzimuthalEqualArea::new(
            Ellipsoid::WGS84,
            req.obs_lat,
            req.obs_lon,
            0.0,
            0.0,
        );
        let wgs84_circle_bbox =
            geodesic_circle_wgs84_bbox(req.obs_lon, req.obs_lat, req.max_radius_m);
        let gaussian_radius_m = Ellipsoid::WGS84.gaussian_radius_m(req.obs_lat);
        Self {
            laea_crs: CrsModel::Laea(laea),
            laea_bbox: [minx, miny, maxx, maxy],
            wgs84_circle_bbox,
            width: w,
            height: h,
            obs_col: ox,
            obs_row: oy,
            step_m,
            gaussian_radius_m,
        }
    }
}

fn percent_decode_simple(raw: &str) -> String {
    let mut out = Vec::with_capacity(raw.len());
    let b = raw.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(hi), Some(lo)) = (hex_val(b[i + 1]), hex_val(b[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn parse_json_f64(v: Option<&Value>, field: &str) -> Result<Option<f64>, EngineError> {
    let Some(val) = v else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val.as_f64().ok_or_else(|| {
        EngineError::BadRequest(format!("viewshed body field '{field}' must be numeric"))
    })?;
    if !n.is_finite() {
        return Err(EngineError::BadRequest(format!(
            "viewshed body field '{field}' must be finite"
        )));
    }
    Ok(Some(n))
}

/// Parse and validate `POST /*/viewshed` JSON body and query/path parameters.
#[allow(clippy::too_many_arguments)]
pub fn parse_viewshed_request(
    body_bytes: &[u8],
    raw_query: &str,
    path_ext: Option<&str>,
    query_format: Option<&str>,
    coord_crs: Option<&CrsModel>,
    max_size_param: u32,
    max_size_explicit: bool,
    max_size_zero: bool,
    width_param: Option<u32>,
    height_param: Option<u32>,
) -> Result<ViewshedRequest, EngineError> {
    let ext = path_ext.or(query_format).unwrap_or("png");
    let format = ViewshedFormat::parse(ext)?;

    if body_bytes.is_empty() {
        return Err(EngineError::BadRequest(
            "missing JSON request body: expected {\"observer\": [lon, lat], ...}".into(),
        ));
    }
    let v: Value = serde_json::from_slice(body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
    let body_crs = extract_geojson_crs(&v)?;
    let eff_crs = coord_crs.or(body_crs.as_ref());

    // Extract observer [x, y] from `observer`, or GeoJSON `Point` / `Feature<Point>`.
    let props = v.get("properties").and_then(Value::as_object);
    let obs_val = if let Some(obs) = v.get("observer") {
        obs
    } else if v.get("type").and_then(Value::as_str) == Some("Point") {
        v.get("coordinates").ok_or_else(|| {
            EngineError::BadRequest("GeoJSON Point missing 'coordinates'".into())
        })?
    } else if v.get("type").and_then(Value::as_str) == Some("Feature") {
        let geom = v.get("geometry").ok_or_else(|| {
            EngineError::BadRequest("GeoJSON Feature missing 'geometry'".into())
        })?;
        if geom.get("type").and_then(Value::as_str) != Some("Point") {
            return Err(EngineError::BadRequest(
                "viewshed GeoJSON Feature geometry must be a Point".into(),
            ));
        }
        geom.get("coordinates").ok_or_else(|| {
            EngineError::BadRequest("GeoJSON Point missing 'coordinates'".into())
        })?
    } else {
        return Err(EngineError::BadRequest(
            "viewshed body must contain 'observer': [lon, lat]".into(),
        ));
    };

    let obs_arr = obs_val.as_array().ok_or_else(|| {
        EngineError::BadRequest("'observer' must be a [x, y] numeric array".into())
    })?;
    if obs_arr.len() < 2 {
        return Err(EngineError::BadRequest(
            "'observer' must have at least 2 numeric elements [x, y]".into(),
        ));
    }
    let raw_x = obs_arr[0].as_f64().ok_or_else(|| {
        EngineError::BadRequest("'observer[0]' must be numeric".into())
    })?;
    let raw_y = obs_arr[1].as_f64().ok_or_else(|| {
        EngineError::BadRequest("'observer[1]' must be numeric".into())
    })?;
    if !raw_x.is_finite() || !raw_y.is_finite() {
        return Err(EngineError::BadRequest(
            "'observer' coordinates must be finite".into(),
        ));
    }

    let (lon_raw, lat_raw) = if let Some(crs) = eff_crs {
        crs.to_lonlat_deg(raw_x, raw_y)
    } else {
        (raw_x, raw_y)
    };
    let obs_lon = normalize_geographic_lon(lon_raw).ok_or_else(|| {
        EngineError::BadRequest(format!(
            "observer longitude {lon_raw} could not be normalized to [-180, 180]"
        ))
    })?;
    if !lat_raw.is_finite() || lat_raw.abs() > 90.0 {
        return Err(EngineError::BadRequest(format!(
            "observer latitude {lat_raw} out of valid range [-90, 90]"
        )));
    }
    let obs_lat = lat_raw;

    let field = |name: &str| v.get(name).or_else(|| props.and_then(|p| p.get(name)));
    let mut observer_height_m = parse_json_f64(field("observer_height_m"), "observer_height_m")?
        .unwrap_or(DEFAULT_VIEWSHED_OBSERVER_HEIGHT_M);
    let mut target_height_m =
        parse_json_f64(field("target_height_m"), "target_height_m")?.unwrap_or(0.0);
    let mut observer_elevation_m =
        parse_json_f64(field("observer_elevation_m"), "observer_elevation_m")?;
    let mut max_radius_m =
        parse_json_f64(field("max_radius_m"), "max_radius_m")?.unwrap_or(DEFAULT_VIEWSHED_MAX_RADIUS_M);
    let mut refraction_k =
        parse_json_f64(field("refraction_k"), "refraction_k")?.unwrap_or(DEFAULT_REFRACTION_K);

    let mut mode = match field("mode") {
        Some(m) => {
            let s = m.as_str().ok_or_else(|| {
                EngineError::BadRequest("'mode' must be a string (binary, agl_deficit, or horizon_angle)".into())
            })?;
            ViewshedMode::parse(s).ok_or_else(|| {
                EngineError::BadRequest(format!(
                    "unsupported viewshed mode '{s}' (expected binary, agl_deficit, min_agl, or horizon_angle)"
                ))
            })?
        }
        None => ViewshedMode::Binary,
    };

    let mut azimuth_range: Option<[f64; 2]> = match field("azimuth_range") {
        Some(val) if !val.is_null() => {
            let arr = val.as_array().ok_or_else(|| {
                EngineError::BadRequest("'azimuth_range' must be [start_deg, end_deg]".into())
            })?;
            if arr.len() != 2 {
                return Err(EngineError::BadRequest(
                    "'azimuth_range' must have exactly 2 elements [start_deg, end_deg]".into(),
                ));
            }
            let s = arr[0].as_f64().ok_or_else(|| {
                EngineError::BadRequest("'azimuth_range[0]' must be numeric".into())
            })?;
            let e = arr[1].as_f64().ok_or_else(|| {
                EngineError::BadRequest("'azimuth_range[1]' must be numeric".into())
            })?;
            Some([s, e])
        }
        _ => None,
    };

    // Optional query string overrides
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
        let k = percent_decode_simple(k_raw);
        let val = percent_decode_simple(v_raw);
        match k.as_str() {
            "observer_height_m" => {
                observer_height_m = val.trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'observer_height_m'".into())
                })?;
            }
            "target_height_m" => {
                target_height_m = val.trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'target_height_m'".into())
                })?;
            }
            "observer_elevation_m" => {
                observer_elevation_m = Some(val.trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'observer_elevation_m'".into())
                })?);
            }
            "max_radius_m" => {
                max_radius_m = val.trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'max_radius_m'".into())
                })?;
            }
            "refraction_k" => {
                refraction_k = val.trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'refraction_k'".into())
                })?;
            }
            "mode" => {
                mode = ViewshedMode::parse(&val).ok_or_else(|| {
                    EngineError::BadRequest(format!(
                        "unsupported viewshed mode '{val}' (expected binary, agl_deficit, min_agl, or horizon_angle)"
                    ))
                })?;
            }
            "azimuth_range" => {
                let parts: Vec<&str> = val.split(',').collect();
                if parts.len() != 2 {
                    return Err(EngineError::BadRequest(
                        "query 'azimuth_range' must be 'start_deg,end_deg'".into(),
                    ));
                }
                let s = parts[0].trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'azimuth_range' start".into())
                })?;
                let e = parts[1].trim().parse::<f64>().map_err(|_| {
                    EngineError::BadRequest("invalid query 'azimuth_range' end".into())
                })?;
                azimuth_range = Some([s, e]);
            }
            _ => {}
        }
    }

    if !observer_height_m.is_finite() || observer_height_m < 0.0 {
        return Err(EngineError::BadRequest(format!(
            "observer_height_m ({observer_height_m}) must be finite and >= 0"
        )));
    }
    if !target_height_m.is_finite() || target_height_m < 0.0 {
        return Err(EngineError::BadRequest(format!(
            "target_height_m ({target_height_m}) must be finite and >= 0"
        )));
    }
    if let Some(oe) = observer_elevation_m
        && !oe.is_finite()
    {
        return Err(EngineError::BadRequest(
            "observer_elevation_m must be finite".into(),
        ));
    }
    if !max_radius_m.is_finite() || max_radius_m <= 0.0 {
        return Err(EngineError::BadRequest(format!(
            "max_radius_m ({max_radius_m}) must be finite and > 0"
        )));
    }
    if max_radius_m > MAX_VIEWSHED_RADIUS_M {
        return Err(EngineError::BadRequest(format!(
            "max_radius_m ({max_radius_m} m) exceeds hard cap ({MAX_VIEWSHED_RADIUS_M} m / 200 km)"
        )));
    }
    if !refraction_k.is_finite() || !(-5.0..=5.0).contains(&refraction_k) {
        return Err(EngineError::BadRequest(format!(
            "refraction_k ({refraction_k}) must be finite within [-5, 5]"
        )));
    }
    if let Some([s, e]) = azimuth_range {
        if !s.is_finite() || !e.is_finite() || !(0.0..=360.0).contains(&s) || !(0.0..=360.0).contains(&e) {
            return Err(EngineError::BadRequest(format!(
                "azimuth_range [{s}, {e}] must contain finite degrees in [0, 360]"
            )));
        }
        if (s - e).abs() < 1e-9 {
            return Err(EngineError::BadRequest(
                "azimuth_range start and end must differ".into(),
            ));
        }
    }

    if width_param.is_some_and(|w| w < 3) || height_param.is_some_and(|h| h < 3) {
        return Err(EngineError::BadRequest(
            "viewshed grid width and height must be >= 3".into(),
        ));
    }
    let max_dim = if max_size_zero {
        MAX_VIEWSHED_GRID_DIM
    } else if max_size_explicit {
        max_size_param.clamp(3, MAX_VIEWSHED_GRID_DIM)
    } else {
        DEFAULT_VIEWSHED_MAX_SIZE
    };
    let width = width_param.unwrap_or(max_dim).clamp(3, MAX_VIEWSHED_GRID_DIM);
    let height = height_param.unwrap_or(max_dim).clamp(3, MAX_VIEWSHED_GRID_DIM);

    Ok(ViewshedRequest {
        obs_lon,
        obs_lat,
        observer_height_m,
        target_height_m,
        observer_elevation_m,
        max_radius_m,
        azimuth_range,
        refraction_k,
        mode,
        width,
        height,
        format,
    })
}

/// Return true if `(obs_lon, obs_lat)` falls inside the COG's full-res pixel grid.
pub fn cog_contains_observer(
    engine: &TileEngine,
    cog: &OpenedCog,
    obs_lon: f64,
    obs_lat: f64,
) -> Result<bool, EngineError> {
    let crs = engine.get_or_build_crs(cog)?;
    let full = cog.index.full_res();
    let wrap_lo = crs.geographic_0_360_min_lon(&full.pixel_to_crs, full.width);
    let wrap_hi = crs.geographic_neg_180_max_lon(&full.pixel_to_crs, full.width);
    let mut lon = obs_lon;
    if let Some(lo) = wrap_lo && lon < lo {
        lon += 360.0;
    } else if let Some(hi) = wrap_hi && lon > hi {
        lon -= 360.0;
    }
    let (sx, sy) = crs.from_lonlat_deg(lon, obs_lat);
    if !sx.is_finite() || !sy.is_finite() {
        return Ok(false);
    }
    let (px, py) = full.crs_to_pixel.forward(sx, sy);
    Ok(px.is_finite()
        && py.is_finite()
        && px >= 0.0
        && px <= full.width as f64
        && py >= 0.0
        && py <= full.height as f64)
}

/// Enforce `COGZILLA_MAX_BATCH_BLOCKS` before decoding COG tiles for the target viewshed grid.
pub fn check_cog_viewshed_block_cap(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    grid: &ViewshedGridSpec,
) -> Result<(), EngineError> {
    let max_blocks = crate::config::Config::global().max_batch_blocks;
    if max_blocks == 0 {
        return Ok(());
    }
    let mut total_blocks = 0usize;
    for cog in cogs {
        let crs = engine.get_or_build_crs(cog)?;
        let dst_bounds = match reproject_wgs84_bounds(grid.wgs84_circle_bbox, &crs) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let cx = 0.5 * (grid.laea_bbox[0] + grid.laea_bbox[2]);
        let cy = 0.5 * (grid.laea_bbox[1] + grid.laea_bbox[3]);
        let (lon0, lat0) = grid.laea_crs.to_lonlat_deg(cx, cy);
        let (lonx, latx) = grid.laea_crs.to_lonlat_deg(cx + grid.step_m, cy);
        let (lony, laty) = grid.laea_crs.to_lonlat_deg(cx, cy + grid.step_m);
        let (sx0, sy0) = crs.from_lonlat_deg(lon0, lat0);
        let (sxx, syx) = crs.from_lonlat_deg(lonx, latx);
        let (sxy, syy) = crs.from_lonlat_deg(lony, laty);
        let rx = (sxx - sx0).hypot(syx - sy0);
        let ry = (sxy - sx0).hypot(syy - sy0);
        let ifd_idx = if rx.is_finite() && ry.is_finite() && rx > 0.0 && ry > 0.0 {
            cog.index.select_ifd(rx, ry)
        } else {
            0
        };
        let ifd = &cog.index.ifds[ifd_idx];
        let (p0x, p0y) = ifd.crs_to_pixel.forward(dst_bounds[0], dst_bounds[1]);
        let (p1x, p1y) = ifd.crs_to_pixel.forward(dst_bounds[2], dst_bounds[3]);
        let min_px = p0x.min(p1x).floor().max(0.0) as u32;
        let max_px = (p0x.max(p1x).ceil().max(0.0) as u32).min(ifd.width);
        let min_py = p0y.min(p1y).floor().max(0.0) as u32;
        let max_py = (p0y.max(p1y).ceil().max(0.0) as u32).min(ifd.height);
        if min_px >= max_px || min_py >= max_py {
            continue;
        }
        let tw = ifd.tile_width.max(1);
        let th = ifd.tile_height.max(1);
        let tx0 = min_px / tw;
        let tx1 = (max_px - 1) / tw;
        let ty0 = min_py / th;
        let ty1 = (max_py - 1) / th;
        let n_tiles = ((tx1 - tx0 + 1) as usize).saturating_mul((ty1 - ty0 + 1) as usize);
        total_blocks = total_blocks.saturating_add(n_tiles);
    }
    if total_blocks > max_blocks {
        return Err(EngineError::BadRequest(format!(
            "viewshed request intersects {total_blocks} blocks, exceeding COGZILLA_MAX_BATCH_BLOCKS ({max_blocks})"
        )));
    }
    Ok(())
}

/// Map `ViewshedError` to the HTTP `EngineError` contract (`404` OOB / `400` observer-on-NaN).
pub fn viewshed_err_to_engine(err: ViewshedError) -> EngineError {
    match err {
        ViewshedError::ObserverOutOfBounds => EngineError::NotFound(err.to_string()),
        ViewshedError::ObserverOnNodata | ViewshedError::InvalidConfig(_) => {
            EngineError::BadRequest(err.to_string())
        }
    }
}

/// Determine the local UTM EPSG code (`326xx` / `327xx`) for mid-latitudes, or `4326` near poles.
pub fn default_geotiff_crs_for_observer(obs_lon: f64, obs_lat: f64) -> Result<(CrsModel, u16), EngineError> {
    if obs_lat.abs() <= 80.0 {
        let zone = (((obs_lon + 180.0) / 6.0).floor() as i32).rem_euclid(60) as u16 + 1;
        let epsg = if obs_lat >= 0.0 {
            32600 + zone
        } else {
            32700 + zone
        };
        let model = CrsModel::from_epsg(epsg)
            .map_err(|e| EngineError::BadRequest(format!("UTM EPSG:{epsg} failed: {e}")))?;
        Ok((model, epsg))
    } else {
        Ok((CrsModel::Geographic, 4326))
    }
}

fn reproject_viewshed_grid(
    out: &ViewshedOutput,
    src_crs: &CrsModel,
    src_bbox: [f64; 4],
    dst_crs: &CrsModel,
    dst_bbox: [f64; 4],
    dst_w: usize,
    dst_h: usize,
) -> ViewshedOutput {
    let sx_step = (src_bbox[2] - src_bbox[0]) / (out.width as f64);
    let sy_step = (src_bbox[3] - src_bbox[1]) / (out.height as f64);
    let dx_step = (dst_bbox[2] - dst_bbox[0]) / (dst_w as f64);
    let dy_step = (dst_bbox[3] - dst_bbox[1]) / (dst_h as f64);
    let nearest_only = out.mode == ViewshedMode::Binary;
    let n_dst = dst_w * dst_h;
    let mut values = vec![f32::NAN; n_dst];
    let mut valid_mask = vec![false; n_dst];
    let mut visible_cells = 0usize;
    let mut evaluated_cells = 0usize;

    for row in 0..dst_h {
        let dy = dst_bbox[3] - (row as f64 + 0.5) * dy_step;
        for col in 0..dst_w {
            let dx = dst_bbox[0] + (col as f64 + 0.5) * dx_step;
            let (lon, lat) = if dst_crs.is_wgs84_degrees() {
                (dx, dy)
            } else {
                dst_crs.to_lonlat_deg(dx, dy)
            };
            if !lon.is_finite() || !lat.is_finite() {
                continue;
            }
            let (sx, sy) = src_crs.from_lonlat_deg(lon, lat);
            if !sx.is_finite() || !sy.is_finite() {
                continue;
            }
            let fx = (sx - src_bbox[0]) / sx_step - 0.5;
            let fy = (src_bbox[3] - sy) / sy_step - 0.5;
            let idx = row * dst_w + col;

            if nearest_only {
                let c = fx.round() as isize;
                let r = fy.round() as isize;
                if c >= 0 && c < out.width as isize && r >= 0 && r < out.height as isize {
                    let si = (r as usize) * out.width + (c as usize);
                    if out.valid_mask[si] {
                        let v = out.values[si];
                        values[idx] = v;
                        valid_mask[idx] = true;
                        evaluated_cells += 1;
                        if v > 0.5 {
                            visible_cells += 1;
                        }
                    }
                }
            } else {
                let c0 = fx.floor() as isize;
                let r0 = fy.floor() as isize;
                let c1 = c0 + 1;
                let r1 = r0 + 1;
                let tx = fx - (c0 as f64);
                let ty = fy - (r0 as f64);
                let mut acc = 0.0_f64;
                let mut wsum = 0.0_f64;
                for (rc, wc) in [(c0, 1.0 - tx), (c1, tx)] {
                    if rc < 0 || rc >= out.width as isize {
                        continue;
                    }
                    for (rr, wr) in [(r0, 1.0 - ty), (r1, ty)] {
                        if rr < 0 || rr >= out.height as isize {
                            continue;
                        }
                        let si = (rr as usize) * out.width + (rc as usize);
                        let v = out.values[si];
                        if out.valid_mask[si] && v.is_finite() {
                            let wt = wc * wr;
                            acc += wt * f64::from(v);
                            wsum += wt;
                        }
                    }
                }
                if wsum > 1e-6 {
                    values[idx] = (acc / wsum) as f32;
                    valid_mask[idx] = true;
                    evaluated_cells += 1;
                }
            }
        }
    }

    ViewshedOutput {
        width: dst_w,
        height: dst_h,
        mode: out.mode,
        values,
        valid_mask,
        visible_cells,
        evaluated_cells,
        observer_ground_elevation_m: out.observer_ground_elevation_m,
    }
}

fn style_viewshed_rgba(
    out: &ViewshedOutput,
    colormap: ColormapName,
    colormap_explicit: bool,
    custom_cmap: Option<&CustomColormap>,
    rescale_bounds: Option<(f32, f32)>,
) -> Vec<u8> {
    let n = out.width * out.height;
    let mut rgba = vec![0u8; n * 4];

    if out.mode == ViewshedMode::Binary && !colormap_explicit && custom_cmap.is_none() && rescale_bounds.is_none() {
        for i in 0..n {
            if !out.valid_mask[i] {
                continue;
            }
            let p = i * 4;
            if out.values[i] > 0.5 {
                rgba[p] = 255;
                rgba[p + 1] = 255;
                rgba[p + 2] = 255;
                rgba[p + 3] = 255;
            } else {
                rgba[p] = 0;
                rgba[p + 1] = 0;
                rgba[p + 2] = 0;
                rgba[p + 3] = 255;
            }
        }
        return rgba;
    }

    let (rmin, rmax) = match rescale_bounds {
        Some((lo, hi)) if (hi - lo).abs() > 1e-9 => (lo, hi),
        _ => match out.mode {
            ViewshedMode::Binary => (0.0_f32, 1.0_f32),
            ViewshedMode::AglDeficit => {
                let mut mx = 1.0_f32;
                for (i, &v) in out.values.iter().enumerate() {
                    if out.valid_mask[i] && v.is_finite() {
                        mx = mx.max(v);
                    }
                }
                (0.0_f32, mx)
            }
            ViewshedMode::HorizonAngle => {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for (i, &v) in out.values.iter().enumerate() {
                    if out.valid_mask[i] && v.is_finite() {
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
                if !mn.is_finite() || (mx - mn).abs() < 1e-6 {
                    (-45.0_f32, 45.0_f32)
                } else {
                    (mn, mx)
                }
            }
        },
    };
    let inv_scale = 255.0_f32 / (rmax - rmin);
    let lut = colormap.lut();

    for i in 0..n {
        if !out.valid_mask[i] {
            continue;
        }
        let v = out.values[i];
        if !v.is_finite() {
            continue;
        }
        let p = i * 4;
        if let Some(cmap) = custom_cmap {
            let px = cmap.lookup(v, rmin, inv_scale);
            rgba[p..p + 4].copy_from_slice(&px);
        } else {
            let idx = ((v - rmin) * inv_scale).round().clamp(0.0, 255.0) as usize;
            let rgb = lut.rgb[idx];
            rgba[p] = rgb[0];
            rgba[p + 1] = rgb[1];
            rgba[p + 2] = rgb[2];
            rgba[p + 3] = 255;
        }
    }
    rgba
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

fn encode_viewshed_geojson(
    out: &ViewshedOutput,
    req: &ViewshedRequest,
    grid: &ViewshedGridSpec,
    dst_crs: &CrsModel,
) -> Result<Bytes, EngineError> {
    let binary_vals: Vec<f64> = out
        .values
        .iter()
        .zip(out.valid_mask.iter())
        .map(|(&v, &ok)| {
            if !ok || !v.is_finite() {
                0.0
            } else {
                match out.mode {
                    ViewshedMode::Binary => {
                        if v > 0.5 { 1.0 } else { 0.0 }
                    }
                    ViewshedMode::AglDeficit => {
                        if v <= 0.0 { 1.0 } else { 0.0 }
                    }
                    ViewshedMode::HorizonAngle => 1.0,
                }
            }
        })
        .collect();

    let cg = ContourGrid::from_pixel_centers(grid.laea_bbox, out.width, out.height, binary_vals)
        .map_err(EngineError::BadRequest)?;
    let polys = contours_to_multipolygon(&cg, 0.5, DEFAULT_MAX_CONTOUR_VERTICES)
        .map_err(EngineError::BadRequest)?;

    let is_dst_geo = dst_crs.is_wgs84_degrees();
    let mut reprojected_polys: Vec<Vec<Vec<[f64; 2]>>> = Vec::with_capacity(polys.len());

    for poly in polys {
        let mut out_rings: Vec<Vec<[f64; 2]>> = Vec::with_capacity(poly.len());
        for (ring_idx, ring) in poly.into_iter().enumerate() {
            let mut coords: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
            let mut prev_lon: Option<f64> = None;
            for pt in ring {
                let (lon, lat) = grid.laea_crs.to_lonlat_deg(pt[0], pt[1]);
                if !lon.is_finite() || !lat.is_finite() {
                    continue;
                }
                let mut rp = if is_dst_geo {
                    [lon, lat]
                } else {
                    let (dx, dy) = dst_crs.from_lonlat_deg(lon, lat);
                    if !dx.is_finite() || !dy.is_finite() {
                        continue;
                    }
                    [dx, dy]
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
            if coords.len() < 4 {
                continue;
            }
            // Enforce exact RFC 7946 closure and winding (CCW exterior, CW hole).
            let first = coords[0];
            *coords.last_mut().unwrap() = first;
            let area = ring_signed_area(&coords);
            if ring_idx == 0 && area < 0.0 {
                coords.reverse();
            } else if ring_idx > 0 && area > 0.0 {
                coords.reverse();
            }
            out_rings.push(coords);
        }
        if !out_rings.is_empty() {
            reprojected_polys.push(out_rings);
        }
    }

    let geometry = if reprojected_polys.len() == 1 {
        serde_json::json!({
            "type": "Polygon",
            "coordinates": reprojected_polys.into_iter().next().unwrap(),
        })
    } else {
        serde_json::json!({
            "type": "MultiPolygon",
            "coordinates": reprojected_polys,
        })
    };

    let fc = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "observer": [req.obs_lon, req.obs_lat],
                "observer_height_m": req.observer_height_m,
                "target_height_m": req.target_height_m,
                "observer_ground_elevation_m": out.observer_ground_elevation_m,
                "max_radius_m": req.max_radius_m,
                "refraction_k": req.refraction_k,
                "mode": out.mode.as_str(),
                "visible_cells": out.visible_cells,
                "evaluated_cells": out.evaluated_cells,
            }
        }]
    });
    let bytes = serde_json::to_vec(&fc).map_err(|e| {
        EngineError::BadRequest(format!("failed to serialize viewshed GeoJSON: {e}"))
    })?;
    if bytes.len() > MAX_CONTOUR_OUTPUT_BYTES {
        return Err(EngineError::BadRequest(format!(
            "viewshed GeoJSON output size ({} bytes) exceeds cap ({MAX_CONTOUR_OUTPUT_BYTES} bytes)",
            bytes.len()
        )));
    }
    Ok(Bytes::from(bytes))
}

/// Run the viewshed kernel over `dem` (sampled on `grid`) and encode the requested output format.
#[allow(clippy::too_many_arguments)]
pub fn execute_viewshed_and_encode(
    engine: &TileEngine,
    dem: &[f32],
    req: &ViewshedRequest,
    grid: &ViewshedGridSpec,
    dst_crs_opt: Option<&(CrsModel, u16)>,
    colormap: ColormapName,
    colormap_explicit: bool,
    custom_cmap: Option<&CustomColormap>,
    rescale_bounds: Option<(f32, f32)>,
    webp_quality: Option<f32>,
    return_mask: bool,
) -> Result<(Bytes, &'static str, [f64; 4], Option<u16>), EngineError> {
    let params = ViewshedParams {
        width: grid.width,
        height: grid.height,
        obs_col: grid.obs_col,
        obs_row: grid.obs_row,
        dx_m: grid.step_m,
        dy_m: grid.step_m,
        observer_height_m: req.observer_height_m,
        target_height_m: req.target_height_m,
        observer_elevation_m: req.observer_elevation_m,
        max_radius_m: req.max_radius_m,
        azimuth_range: req.azimuth_range,
        refraction_k: req.refraction_k,
        gaussian_radius_m: grid.gaussian_radius_m,
        mode: req.mode,
    };

    let raw_out = if let Some(gpu) = engine.gpu.as_ref()
        && let Some(gpu_out) = gpu.try_viewshed_polar(dem, &params)
    {
        gpu_out
    } else {
        compute_viewshed(dem, &params).map_err(viewshed_err_to_engine)?
    };

    if req.format == ViewshedFormat::GeoJson {
        let (dst_crs, dst_epsg) = dst_crs_opt
            .cloned()
            .unwrap_or((CrsModel::Geographic, 4326));
        let dst_bbox = if dst_crs.is_wgs84_degrees() {
            normalize_render_bbox(grid.wgs84_circle_bbox, &dst_crs)?
        } else {
            reproject_wgs84_bounds(grid.wgs84_circle_bbox, &dst_crs)?
        };
        let bytes = encode_viewshed_geojson(&raw_out, req, grid, &dst_crs)?;
        return Ok((bytes, req.format.content_type(), dst_bbox, Some(dst_epsg)));
    }

    let (eff_out, eff_bbox, eff_epsg) = if let Some((dst_crs, dst_epsg)) = dst_crs_opt {
        let dst_bbox = if dst_crs.is_wgs84_degrees() {
            normalize_render_bbox(grid.wgs84_circle_bbox, dst_crs)?
        } else {
            reproject_wgs84_bounds(grid.wgs84_circle_bbox, dst_crs)?
        };
        let reprojected = reproject_viewshed_grid(
            &raw_out,
            &grid.laea_crs,
            grid.laea_bbox,
            dst_crs,
            dst_bbox,
            grid.width,
            grid.height,
        );
        (reprojected, dst_bbox, Some(*dst_epsg))
    } else if req.format == ViewshedFormat::Tif {
        let (tif_crs, tif_epsg) = default_geotiff_crs_for_observer(req.obs_lon, req.obs_lat)?;
        let dst_bbox = reproject_wgs84_bounds(grid.wgs84_circle_bbox, &tif_crs)?;
        let reprojected = reproject_viewshed_grid(
            &raw_out,
            &grid.laea_crs,
            grid.laea_bbox,
            &tif_crs,
            dst_bbox,
            grid.width,
            grid.height,
        );
        (reprojected, dst_bbox, Some(tif_epsg))
    } else {
        (raw_out, grid.wgs84_circle_bbox, Some(4326))
    };

    let w = eff_out.width;
    let h = eff_out.height;
    let ct = req.format.content_type();
    let bytes = match req.format {
        ViewshedFormat::Png => {
            let rgba = style_viewshed_rgba(
                &eff_out,
                colormap,
                colormap_explicit,
                custom_cmap,
                rescale_bounds,
            );
            encode_rgba_output(w, h, &rgba, OutputFormat::Png, return_mask)
        }
        ViewshedFormat::Webp => {
            let rgba = style_viewshed_rgba(
                &eff_out,
                colormap,
                colormap_explicit,
                custom_cmap,
                rescale_bounds,
            );
            encode_rgba_output(
                w,
                h,
                &rgba,
                OutputFormat::Webp {
                    quality: webp_quality,
                },
                return_mask,
            )
        }
        ViewshedFormat::Npy => {
            if eff_out.mode == ViewshedMode::Binary {
                let u8_vals: Vec<f32> = eff_out
                    .values
                    .iter()
                    .zip(eff_out.valid_mask.iter())
                    .map(|(&v, &ok)| {
                        if !ok || !v.is_finite() {
                            f32::NAN
                        } else if v > 0.5 {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                encode_npy_typed(&u8_vals, 1, h, w, SampleType::Uint8, Some(0.0), return_mask)
            } else {
                encode_npy_typed(
                    &eff_out.values,
                    1,
                    h,
                    w,
                    SampleType::Float32,
                    Some(f32::NAN),
                    return_mask,
                )
            }
        }
        ViewshedFormat::Tif => {
            let epsg = eff_epsg.unwrap_or(4326);
            if eff_out.mode == ViewshedMode::Binary {
                let bands = if return_mask { 2u16 } else { 1u16 };
                let extra: &[u16] = if return_mask { &[2] } else { &[] };
                let spec = GeoTiffSpec {
                    width: w as u32,
                    height: h as u32,
                    bands,
                    sample: GeoTiffSample::U8,
                    sample_format_tag: false,
                    layout: GeoTiffLayout::Chunky,
                    photometric: GeoTiffPhotometric::MinIsBlack,
                    extra_samples: extra,
                    nodata: None,
                    bbox: eff_bbox,
                    epsg,
                };
                write_geotiff(&spec, |buf| {
                    for i in 0..(w * h) {
                        let v = if eff_out.valid_mask[i] && eff_out.values[i] > 0.5 {
                            1u8
                        } else {
                            0u8
                        };
                        buf.extend_from_slice(&[v]);
                        if return_mask {
                            buf.extend_from_slice(&[if eff_out.valid_mask[i] { 255u8 } else { 0u8 }]);
                        }
                    }
                })
            } else {
                let mut raw = Vec::with_capacity(w * h * 4);
                for i in 0..(w * h) {
                    let v = if eff_out.valid_mask[i] {
                        eff_out.values[i]
                    } else {
                        f32::NAN
                    };
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                encode_geotiff_f32(w as u32, h as u32, &raw, eff_bbox, epsg, return_mask)
            }
        }
        ViewshedFormat::GeoJson => unreachable!(),
    };

    Ok((bytes, ct, eff_bbox, eff_epsg))
}
