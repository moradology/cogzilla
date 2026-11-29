//! Morton-batched multi-patch tensor extraction & POSIX UStar WebDataset streaming (#802).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::{
    ResampleMode, compute_nodata_pct, encode_safetensors_f32, encode_ustar_sample_pair,
    ustar_eof_trailer, wrap_raw_f32_as_npy_with_mask,
};
use cogzilla_proj::{CrsModel, auto_utm_epsg, normalize_geographic_lon};
use cogzilla_raster::Affine2D;
use futures_util::stream::{self, Stream, StreamExt};

use crate::engine::EngineError;
use crate::stats::point_batch::morton2d;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchFormat {
    Npy,
    Safetensors,
}

impl PatchFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Npy => "npy",
            Self::Safetensors => "safetensors",
        }
    }

    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "npy" => Ok(Self::Npy),
            "safetensors" => Ok(Self::Safetensors),
            other => Err(EngineError::BadRequest(format!(
                "unsupported patch format '{other}' (expected 'npy' or 'safetensors')"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchOnError {
    Fail,
    Skip,
}

impl PatchOnError {
    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fail" => Ok(Self::Fail),
            "skip" => Ok(Self::Skip),
            other => Err(EngineError::BadRequest(format!(
                "unsupported on_error '{other}' (expected 'fail' or 'skip')"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchOrder {
    Morton,
    Input,
}

impl PatchOrder {
    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "morton" => Ok(Self::Morton),
            "input" => Ok(Self::Input),
            other => Err(EngineError::BadRequest(format!(
                "unsupported order '{other}' (expected 'morton' or 'input')"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub enum PatchDstCrs {
    AutoUtm,
    Explicit(CrsModel, u16),
    Default,
}

#[derive(Debug, Clone)]
pub enum PatchInputs {
    Centers(Vec<[f64; 2]>),
    Bboxes(Vec<[f64; 4]>),
}

impl PatchInputs {
    pub fn len(&self) -> usize {
        match self {
            Self::Centers(v) => v.len(),
            Self::Bboxes(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Body-level raster option overrides accepted on `POST /*/patches` alongside query params.
#[derive(Debug, Clone, Default)]
pub struct PatchBodyRasterOpts {
    pub bidx: Option<Vec<u16>>,
    pub assets: Option<Vec<String>>,
    pub asset_bidx: Option<Vec<(String, Vec<u16>)>>,
    pub unscale: Option<bool>,
    pub nodata: Option<Option<f32>>,
    pub resample: Option<ResampleMode>,
    pub return_mask: Option<bool>,
    pub expression: Option<String>,
    pub variable: Option<String>,
    pub group: Option<String>,
    pub sel: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct PatchBatchSpec {
    pub inputs: PatchInputs,
    pub patch_w: u32,
    pub patch_h: u32,
    pub gsd_m: Option<f64>,
    pub dst_crs: PatchDstCrs,
    pub coord_crs: Option<(CrsModel, u16)>,
    pub format: PatchFormat,
    pub nodata_max_pct: f64,
    pub on_error: PatchOnError,
    pub order: PatchOrder,
    pub raster: PatchBodyRasterOpts,
}

#[derive(Debug, Clone)]
pub struct PlannedChip {
    pub orig_idx: usize,
    pub morton_key: u64,
    pub morton_rank: usize,
    pub bbox: [f64; 4],
    pub wgs84_bbox: [f64; 4],
    pub dst_crs: CrsModel,
    pub dst_epsg: u16,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone)]
pub enum MortonGridHint {
    Native {
        crs: Box<CrsModel>,
        crs_to_pixel: Affine2D,
        tile_w: f64,
        tile_h: f64,
    },
    Geographic,
}

fn parse_patch_size(val: Option<&serde_json::Value>, max_ts: u32) -> Result<(u32, u32), EngineError> {
    let Some(v) = val else {
        let d = 256u32.min(max_ts);
        return Ok((d, d));
    };
    let check = |dim: u64, label: &str| -> Result<u32, EngineError> {
        if dim == 0 || dim > u64::from(max_ts) {
            return Err(EngineError::BadRequest(format!(
                "{label} {dim} out of range (expected 1..={max_ts})"
            )));
        }
        Ok(dim as u32)
    };
    if let Some(n) = v.as_u64() {
        let d = check(n, "patch_size")?;
        return Ok((d, d));
    }
    if let Some(arr) = v.as_array()
        && arr.len() == 2
        && let (Some(w), Some(h)) = (arr[0].as_u64(), arr[1].as_u64())
    {
        return Ok((check(w, "patch_size[0]")?, check(h, "patch_size[1]")?));
    }
    Err(EngineError::BadRequest(
        "patch_size must be a positive integer or [width, height] pair".into(),
    ))
}

fn parse_bidx_json(v: &serde_json::Value) -> Result<Vec<u16>, EngineError> {
    let mut out = Vec::new();
    match v {
        serde_json::Value::Number(n) => {
            let b = n
                .as_u64()
                .filter(|&x| (1..=u16::MAX as u64).contains(&x))
                .ok_or_else(|| EngineError::BadRequest("bidx values must be >= 1".into()))?;
            out.push(b as u16);
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                let b = item
                    .as_u64()
                    .filter(|&x| (1..=u16::MAX as u64).contains(&x))
                    .ok_or_else(|| EngineError::BadRequest("bidx values must be >= 1".into()))?;
                out.push(b as u16);
            }
        }
        serde_json::Value::String(s) => {
            for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                let b: u16 = tok
                    .parse()
                    .ok()
                    .filter(|&x| x >= 1)
                    .ok_or_else(|| EngineError::BadRequest(format!("invalid bidx '{tok}'")))?;
                out.push(b);
            }
        }
        _ => {
            return Err(EngineError::BadRequest(
                "bidx must be an integer, array of integers, or comma-separated string".into(),
            ));
        }
    }
    if out.is_empty() {
        return Err(EngineError::BadRequest("bidx cannot be empty".into()));
    }
    Ok(out)
}

fn parse_string_list(v: &serde_json::Value, field: &str) -> Result<Vec<String>, EngineError> {
    match v {
        serde_json::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        EngineError::BadRequest(format!("{field} elements must be non-empty strings"))
                    })?;
                out.push(s.to_string());
            }
            Ok(out)
        }
        serde_json::Value::String(s) => Ok(s
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect()),
        _ => Err(EngineError::BadRequest(format!(
            "{field} must be a string or array of strings"
        ))),
    }
}

fn parse_asset_bidx_json(v: &serde_json::Value) -> Result<Vec<(String, Vec<u16>)>, EngineError> {
    let mut out = Vec::new();
    match v {
        serde_json::Value::Object(map) => {
            for (name, bands_val) in map {
                let bands = parse_bidx_json(bands_val)?;
                out.push((name.clone(), bands));
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    EngineError::BadRequest("asset_bidx array entries must be 'asset|1,2' strings".into())
                })?;
                let (name, rest) = s.split_once('|').ok_or_else(|| {
                    EngineError::BadRequest(format!("invalid asset_bidx entry '{s}' (expected 'asset|1,2')"))
                })?;
                let mut bands = Vec::new();
                for tok in rest.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    let b: u16 = tok
                        .parse()
                        .ok()
                        .filter(|&x| x >= 1)
                        .ok_or_else(|| EngineError::BadRequest(format!("invalid asset_bidx band '{tok}'")))?;
                    bands.push(b);
                }
                if name.trim().is_empty() || bands.is_empty() {
                    return Err(EngineError::BadRequest(format!(
                        "invalid asset_bidx entry '{s}'"
                    )));
                }
                out.push((name.trim().to_string(), bands));
            }
        }
        _ => {
            return Err(EngineError::BadRequest(
                "asset_bidx must be an object {\"asset\": [1, 2]} or array of 'asset|1,2' strings"
                    .into(),
            ));
        }
    }
    Ok(out)
}

pub(crate) fn parse_resample_str(s: &str) -> Result<ResampleMode, EngineError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nearest" => Ok(ResampleMode::Nearest),
        "bilinear" => Ok(ResampleMode::Bilinear),
        "cubic" => Ok(ResampleMode::Cubic),
        "cubicspline" | "cubic_spline" => Ok(ResampleMode::CubicSpline),
        "lanczos" => Ok(ResampleMode::Lanczos),
        "average" => Ok(ResampleMode::Average),
        "mode" => Ok(ResampleMode::Mode),
        "gauss" => Ok(ResampleMode::Gauss),
        "rms" => Ok(ResampleMode::Rms),
        "min" => Ok(ResampleMode::Min),
        "max" => Ok(ResampleMode::Max),
        "med" | "median" => Ok(ResampleMode::Med),
        "q1" => Ok(ResampleMode::Q1),
        "q3" => Ok(ResampleMode::Q3),
        "sum" => Ok(ResampleMode::Sum),
        other => Err(EngineError::BadRequest(format!(
            "unsupported resampling method '{other}'"
        ))),
    }
}

/// Parse and validate a `POST /*/patches` JSON body.
pub fn parse_patches_request(
    body_bytes: &[u8],
    query_coord_crs: Option<(CrsModel, u16)>,
    query_dst_crs: Option<(CrsModel, u16)>,
    query_dst_auto_utm: bool,
    query_format: Option<&str>,
) -> Result<PatchBatchSpec, EngineError> {
    if body_bytes.is_empty() {
        return Err(EngineError::BadRequest(
            "expected JSON body with 'centers' or 'bboxes' array".into(),
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| EngineError::BadRequest("JSON body must be an object".into()))?;

    let has_centers = obj.contains_key("centers");
    let has_bboxes = obj.contains_key("bboxes");
    if has_centers && has_bboxes {
        return Err(EngineError::BadRequest(
            "specify either 'centers' or 'bboxes', not both".into(),
        ));
    }
    if !has_centers && !has_bboxes {
        return Err(EngineError::BadRequest(
            "JSON body must contain 'centers' or 'bboxes'".into(),
        ));
    }

    let cfg = crate::config::Config::global();
    let inputs = if let Some(c_val) = obj.get("centers") {
        let arr = c_val.as_array().ok_or_else(|| {
            EngineError::BadRequest("'centers' must be an array of [x, y] pairs".into())
        })?;
        if cfg.max_batch_patches > 0 && arr.len() > cfg.max_batch_patches {
            return Err(EngineError::BadRequest(format!(
                "batch patch count {} exceeds COGZILLA_MAX_BATCH_PATCHES ({})",
                arr.len(),
                cfg.max_batch_patches
            )));
        }
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let pair = item.as_array().ok_or_else(|| {
                EngineError::BadRequest(format!("centers[{i}] must be an [x, y] array"))
            })?;
            if pair.len() < 2 {
                return Err(EngineError::BadRequest(format!(
                    "centers[{i}] must have 2 numeric elements"
                )));
            }
            let (Some(x), Some(y)) = (pair[0].as_f64(), pair[1].as_f64()) else {
                return Err(EngineError::BadRequest(format!(
                    "centers[{i}] coordinates must be numeric"
                )));
            };
            if !x.is_finite() || !y.is_finite() {
                return Err(EngineError::BadRequest(format!(
                    "centers[{i}] coordinates must be finite"
                )));
            }
            out.push([x, y]);
        }
        PatchInputs::Centers(out)
    } else {
        let arr = obj
            .get("bboxes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                EngineError::BadRequest(
                    "'bboxes' must be an array of [minx, miny, maxx, maxy] boxes".into(),
                )
            })?;
        if cfg.max_batch_patches > 0 && arr.len() > cfg.max_batch_patches {
            return Err(EngineError::BadRequest(format!(
                "batch patch count {} exceeds COGZILLA_MAX_BATCH_PATCHES ({})",
                arr.len(),
                cfg.max_batch_patches
            )));
        }
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let b = item.as_array().ok_or_else(|| {
                EngineError::BadRequest(format!("bboxes[{i}] must be a [minx, miny, maxx, maxy] array"))
            })?;
            if b.len() != 4 {
                return Err(EngineError::BadRequest(format!(
                    "bboxes[{i}] must have 4 numeric elements"
                )));
            }
            let (Some(x0), Some(y0), Some(x1), Some(y1)) =
                (b[0].as_f64(), b[1].as_f64(), b[2].as_f64(), b[3].as_f64())
            else {
                return Err(EngineError::BadRequest(format!(
                    "bboxes[{i}] coordinates must be numeric"
                )));
            };
            if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                return Err(EngineError::BadRequest(format!(
                    "bboxes[{i}] coordinates must be finite"
                )));
            }
            out.push([x0, y0, x1, y1]);
        }
        PatchInputs::Bboxes(out)
    };

    let (patch_w, patch_h) = parse_patch_size(obj.get("patch_size"), cfg.max_tilesize)?;

    let gsd_m = match obj.get("gsd_m") {
        Some(v) if !v.is_null() => {
            let g = v.as_f64().ok_or_else(|| {
                EngineError::BadRequest("'gsd_m' must be a positive finite number".into())
            })?;
            if !g.is_finite() || g <= 0.0 {
                return Err(EngineError::BadRequest(
                    "'gsd_m' must be a positive finite number".into(),
                ));
            }
            Some(g)
        }
        _ => None,
    };

    let coord_crs = match obj.get("coord_crs").and_then(|v| v.as_str()) {
        Some(s) => Some(
            crate::http::parse_coord_crs_with_epsg(s).map_err(EngineError::BadRequest)?,
        ),
        None => query_coord_crs,
    };

    let dst_crs = if let Some(s) = obj.get("dst_crs").and_then(|v| v.as_str()) {
        if s.trim().eq_ignore_ascii_case("auto_utm") {
            PatchDstCrs::AutoUtm
        } else {
            let (crs, epsg) =
                crate::http::parse_coord_crs_with_epsg(s).map_err(EngineError::BadRequest)?;
            PatchDstCrs::Explicit(crs, epsg)
        }
    } else if obj.contains_key("dst_crs") && !obj["dst_crs"].is_null() {
        return Err(EngineError::BadRequest(
            "'dst_crs' must be 'auto_utm' or a valid CRS string like 'EPSG:32610'".into(),
        ));
    } else if query_dst_auto_utm {
        PatchDstCrs::AutoUtm
    } else if let Some((crs, epsg)) = query_dst_crs {
        PatchDstCrs::Explicit(crs, epsg)
    } else {
        PatchDstCrs::Default
    };

    let format = if let Some(v) = obj.get("format") {
        let s = v.as_str().ok_or_else(|| {
            EngineError::BadRequest("'format' must be 'npy' or 'safetensors'".into())
        })?;
        PatchFormat::parse(s)?
    } else if let Some(qf) = query_format {
        PatchFormat::parse(qf)?
    } else {
        PatchFormat::Npy
    };

    let nodata_max_pct = match obj.get("nodata_max_pct") {
        Some(v) if !v.is_null() => {
            let p = v.as_f64().ok_or_else(|| {
                EngineError::BadRequest("'nodata_max_pct' must be a number in 0.0..=100.0".into())
            })?;
            if !p.is_finite() || !(0.0..=100.0).contains(&p) {
                return Err(EngineError::BadRequest(
                    "'nodata_max_pct' must be in 0.0..=100.0".into(),
                ));
            }
            p
        }
        _ => 100.0,
    };

    let on_error = match obj.get("on_error") {
        Some(v) if !v.is_null() => {
            let s = v.as_str().ok_or_else(|| {
                EngineError::BadRequest("'on_error' must be 'fail' or 'skip'".into())
            })?;
            PatchOnError::parse(s)?
        }
        _ => PatchOnError::Fail,
    };

    let order = match obj.get("order") {
        Some(v) if !v.is_null() => {
            let s = v.as_str().ok_or_else(|| {
                EngineError::BadRequest("'order' must be 'morton' or 'input'".into())
            })?;
            PatchOrder::parse(s)?
        }
        _ => PatchOrder::Morton,
    };

    let mut raster = PatchBodyRasterOpts::default();
    if let Some(v) = obj.get("bidx").filter(|v| !v.is_null()) {
        raster.bidx = Some(parse_bidx_json(v)?);
    }
    if let Some(v) = obj.get("assets").filter(|v| !v.is_null()) {
        raster.assets = Some(parse_string_list(v, "assets")?);
    }
    if let Some(v) = obj.get("asset_bidx").filter(|v| !v.is_null()) {
        raster.asset_bidx = Some(parse_asset_bidx_json(v)?);
    }
    if let Some(v) = obj.get("unscale").filter(|v| !v.is_null()) {
        raster.unscale = Some(v.as_bool().ok_or_else(|| {
            EngineError::BadRequest("'unscale' must be a boolean".into())
        })?);
    }
    if let Some(v) = obj.get("nodata") {
        if v.is_null() {
            raster.nodata = Some(None);
        } else if let Some(n) = v.as_f64() {
            if !n.is_finite() {
                return Err(EngineError::BadRequest("'nodata' must be finite".into()));
            }
            raster.nodata = Some(Some(n as f32));
        } else {
            return Err(EngineError::BadRequest(
                "'nodata' must be a finite number or null".into(),
            ));
        }
    }
    if let Some(v) = obj
        .get("resampling")
        .or_else(|| obj.get("resample"))
        .filter(|v| !v.is_null())
    {
        let s = v.as_str().ok_or_else(|| {
            EngineError::BadRequest("'resampling' must be a string".into())
        })?;
        raster.resample = Some(parse_resample_str(s)?);
    }
    if let Some(v) = obj.get("return_mask").filter(|v| !v.is_null()) {
        raster.return_mask = Some(v.as_bool().ok_or_else(|| {
            EngineError::BadRequest("'return_mask' must be a boolean".into())
        })?);
    }
    if let Some(v) = obj
        .get("expression")
        .or_else(|| obj.get("expr"))
        .filter(|v| !v.is_null())
    {
        let s = v.as_str().ok_or_else(|| {
            EngineError::BadRequest("'expression' must be a string".into())
        })?;
        if !s.trim().is_empty() {
            raster.expression = Some(s.to_string());
        }
    }
    if let Some(v) = obj.get("variable").filter(|v| !v.is_null()) {
        let s = v.as_str().ok_or_else(|| {
            EngineError::BadRequest("'variable' must be a string".into())
        })?;
        if !s.trim().is_empty() {
            raster.variable = Some(s.to_string());
        }
    }
    if let Some(v) = obj.get("group").filter(|v| !v.is_null()) {
        let s = v.as_str().ok_or_else(|| {
            EngineError::BadRequest("'group' must be a string".into())
        })?;
        if !s.trim().is_empty() {
            raster.group = Some(s.to_string());
        }
    }
    if let Some(v) = obj.get("sel").filter(|v| !v.is_null()) {
        raster.sel = Some(parse_string_list(v, "sel")?);
    }

    Ok(PatchBatchSpec {
        inputs,
        patch_w,
        patch_h,
        gsd_m,
        dst_crs,
        coord_crs,
        format,
        nodata_max_pct,
        on_error,
        order,
        raster,
    })
}

fn coord_to_norm_wgs84(
    x: f64,
    y: f64,
    coord_crs: Option<&(CrsModel, u16)>,
    label: &str,
) -> Result<(f64, f64), EngineError> {
    let (lon, lat) = match coord_crs {
        None => {
            if x.abs() > 360.0 || y.abs() > 90.0 {
                return Err(EngineError::BadRequest(format!(
                    "{label} [{x}, {y}] is outside WGS84 lon/lat bounds ([-360, 360] x [-90, 90]); \
                     if coordinates are in a projected CRS, pass coord_crs=EPSG:<code>"
                )));
            }
            (x, y)
        }
        Some((crs, _)) if crs.is_wgs84_degrees() => (x, y),
        Some((CrsModel::Epsg3857, _)) => cogzilla_proj::mercator_to_lonlat_deg(x, y),
        Some((crs, _)) => crs.to_lonlat_deg(x, y),
    };
    if !lon.is_finite() || !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
        return Err(EngineError::BadRequest(format!(
            "{label} [{x}, {y}] could not be transformed to valid WGS84 coordinates"
        )));
    }
    let norm_lon = normalize_geographic_lon(lon).ok_or_else(|| {
        EngineError::BadRequest(format!(
            "{label} [{x}, {y}] longitude is outside valid geographic range"
        ))
    })?;
    Ok((norm_lon, lat))
}

fn compute_morton_key(lon: f64, lat: f64, hint: &MortonGridHint) -> u64 {
    match hint {
        MortonGridHint::Native {
            crs,
            crs_to_pixel,
            tile_w,
            tile_h,
        } => {
            let (sx, sy) = crs.from_lonlat_deg(lon, lat);
            if sx.is_finite() && sy.is_finite() {
                let (col, row) = crs_to_pixel.forward(sx, sy);
                if col.is_finite() && row.is_finite() {
                    let tx = (col / (*tile_w).max(1.0)).floor().clamp(0.0, u32::MAX as f64) as u32;
                    let ty = (row / (*tile_h).max(1.0)).floor().clamp(0.0, u32::MAX as f64) as u32;
                    return morton2d(tx, ty);
                }
            }
            let qx = ((lon + 180.0) * 10_000.0).clamp(0.0, 3_600_000.0) as u32;
            let qy = ((lat + 90.0) * 10_000.0).clamp(0.0, 1_800_000.0) as u32;
            morton2d(qx, qy)
        }
        MortonGridHint::Geographic => {
            let qx = ((lon + 180.0) * 10_000.0).clamp(0.0, 3_600_000.0) as u32;
            let qy = ((lat + 90.0) * 10_000.0).clamp(0.0, 1_800_000.0) as u32;
            morton2d(qx, qy)
        }
    }
}

/// Plan per-chip target CRS, bounding boxes, and Morton Z-order execution schedule.
pub fn plan_chips(
    spec: &PatchBatchSpec,
    inferred_gsd_m: Option<f64>,
    hint: &MortonGridHint,
) -> Result<Vec<PlannedChip>, EngineError> {
    let mut planned = Vec::with_capacity(spec.inputs.len());
    match &spec.inputs {
        PatchInputs::Centers(centers) => {
            let gsd_m = spec
                .gsd_m
                .or(inferred_gsd_m.filter(|g| g.is_finite() && *g > 0.0))
                .ok_or_else(|| {
                    EngineError::BadRequest("missing required 'gsd_m' for 'centers'".into())
                })?;
            let half_w_m = 0.5 * f64::from(spec.patch_w) * gsd_m;
            let half_h_m = 0.5 * f64::from(spec.patch_h) * gsd_m;

            for (orig_idx, &[x, y]) in centers.iter().enumerate() {
                let (norm_lon, lat) = coord_to_norm_wgs84(
                    x,
                    y,
                    spec.coord_crs.as_ref(),
                    &format!("centers[{orig_idx}]"),
                )?;
                let (dst_crs, dst_epsg) = match &spec.dst_crs {
                    PatchDstCrs::AutoUtm | PatchDstCrs::Default => {
                        let epsg = auto_utm_epsg(norm_lon, lat).ok_or_else(|| {
                            EngineError::BadRequest(format!(
                                "centers[{orig_idx}] ({norm_lon}, {lat}) has no valid UTM/UPS zone"
                            ))
                        })?;
                        let crs = CrsModel::from_epsg(epsg).map_err(|e| {
                            EngineError::BadRequest(format!("EPSG:{epsg} unavailable: {e}"))
                        })?;
                        (crs, epsg)
                    }
                    PatchDstCrs::Explicit(crs, epsg) => (crs.clone(), *epsg),
                };

                let bbox = if dst_crs.is_geographic() {
                    let half_lat = half_h_m / 111_320.0;
                    let cos_lat = lat.to_radians().cos().abs().max(1e-4);
                    let half_lon = half_w_m / (111_320.0 * cos_lat);
                    [
                        norm_lon - half_lon,
                        (lat - half_lat).max(-90.0),
                        norm_lon + half_lon,
                        (lat + half_lat).min(90.0),
                    ]
                } else {
                    let (cx, cy) = dst_crs.from_lonlat_deg(norm_lon, lat);
                    if !cx.is_finite() || !cy.is_finite() {
                        return Err(EngineError::BadRequest(format!(
                            "centers[{orig_idx}] ({norm_lon}, {lat}) failed projection to EPSG:{dst_epsg}"
                        )));
                    }
                    [cx - half_w_m, cy - half_h_m, cx + half_w_m, cy + half_h_m]
                };
                let wgs84_bbox = crate::http::bbox_to_wgs84(bbox, Some(&dst_crs))
                    .unwrap_or([norm_lon, lat, norm_lon, lat]);
                let morton_key = compute_morton_key(norm_lon, lat, hint);
                planned.push(PlannedChip {
                    orig_idx,
                    morton_key,
                    morton_rank: orig_idx,
                    bbox,
                    wgs84_bbox,
                    dst_crs,
                    dst_epsg,
                    width: spec.patch_w,
                    height: spec.patch_h,
                });
            }
        }
        PatchInputs::Bboxes(bboxes) => {
            for (orig_idx, &[x0, y0, x1, y1]) in bboxes.iter().enumerate() {
                if spec.coord_crs.is_none()
                    && (x0.abs() > 360.0 || x1.abs() > 360.0 || y0.abs() > 90.0 || y1.abs() > 90.0)
                {
                    return Err(EngineError::BadRequest(format!(
                        "bboxes[{orig_idx}] is outside WGS84 lon/lat bounds; pass coord_crs=EPSG:<code>"
                    )));
                }
                if y0 >= y1
                    || (!spec.coord_crs.as_ref().is_none_or(|(c, _)| c.is_geographic())
                        && x0 >= x1)
                {
                    return Err(EngineError::BadRequest(format!(
                        "bboxes[{orig_idx}] has invalid ordering [{x0}, {y0}, {x1}, {y1}]"
                    )));
                }
                if spec
                    .coord_crs
                    .as_ref()
                    .is_none_or(|(c, _)| c.is_geographic())
                    && x0 == x1
                {
                    return Err(EngineError::BadRequest(format!(
                        "bboxes[{orig_idx}] has zero width"
                    )));
                }

                let wgs84_bbox = crate::http::bbox_to_wgs84(
                    [x0, y0, x1, y1],
                    spec.coord_crs.as_ref().map(|(c, _)| c),
                )?;
                let c_lon_raw = 0.5 * (wgs84_bbox[0] + wgs84_bbox[2]);
                let c_lat = (0.5 * (wgs84_bbox[1] + wgs84_bbox[3])).clamp(-90.0, 90.0);
                let c_lon = normalize_geographic_lon(c_lon_raw).unwrap_or(0.0);

                let (dst_crs, dst_epsg) = match &spec.dst_crs {
                    PatchDstCrs::AutoUtm => {
                        let epsg = auto_utm_epsg(c_lon, c_lat).ok_or_else(|| {
                            EngineError::BadRequest(format!(
                                "bboxes[{orig_idx}] centroid ({c_lon}, {c_lat}) has no valid UTM/UPS zone"
                            ))
                        })?;
                        let crs = CrsModel::from_epsg(epsg).map_err(|e| {
                            EngineError::BadRequest(format!("EPSG:{epsg} unavailable: {e}"))
                        })?;
                        (crs, epsg)
                    }
                    PatchDstCrs::Explicit(crs, epsg) => (crs.clone(), *epsg),
                    PatchDstCrs::Default => match &spec.coord_crs {
                        Some((crs, epsg)) => (crs.clone(), *epsg),
                        None => (CrsModel::Geographic, 4326),
                    },
                };

                let bbox = if spec
                    .coord_crs
                    .as_ref()
                    .is_some_and(|(_, e)| *e == dst_epsg)
                    || (spec.coord_crs.is_none() && dst_epsg == 4326)
                {
                    [x0, y0, x1, y1]
                } else {
                    crate::http::reproject_wgs84_bounds(wgs84_bbox, &dst_crs)?
                };
                let morton_key = compute_morton_key(c_lon, c_lat, hint);
                planned.push(PlannedChip {
                    orig_idx,
                    morton_key,
                    morton_rank: orig_idx,
                    bbox,
                    wgs84_bbox,
                    dst_crs,
                    dst_epsg,
                    width: spec.patch_w,
                    height: spec.patch_h,
                });
            }
        }
    }

    if spec.order == PatchOrder::Morton {
        planned.sort_by_key(|c| (c.morton_key, c.orig_idx));
    }
    for (rank, chip) in planned.iter_mut().enumerate() {
        chip.morton_rank = rank;
    }
    Ok(planned)
}

/// Build the streaming POSIX UStar `.tar` chunk stream for planned chips with bounded
/// concurrency (`O(chip_concurrency * single_chip_bytes)` peak memory).
pub fn build_patches_tar_stream<F, Fut>(
    planned: Vec<PlannedChip>,
    format: PatchFormat,
    return_mask: bool,
    nodata_max_pct: f64,
    on_error: PatchOnError,
    band_names: Arc<Vec<String>>,
    num_bands: usize,
    render_chip: F,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>
where
    F: Fn(PlannedChip) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Bytes, EngineError>> + Send + 'static,
{
    let concurrency = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 8);
    let render_fn = Arc::new(render_chip);

    let chip_stream = stream::iter(planned)
        .map(move |chip| {
            let render = Arc::clone(&render_fn);
            let bnames = Arc::clone(&band_names);
            async move {
                let raw_f32 = match render(chip.clone()).await {
                    Ok(b) => b,
                    Err(e) => {
                        return match on_error {
                            PatchOnError::Skip => Ok(None),
                            PatchOnError::Fail => Err(std::io::Error::other(e.to_string())),
                        };
                    }
                };
                let n_px = (chip.width as usize).saturating_mul(chip.height as usize);
                let expected_plane = n_px.saturating_mul(4);
                let eff_bands = if expected_plane > 0 && raw_f32.len() >= expected_plane {
                    raw_f32.len() / expected_plane
                } else {
                    num_bands
                };
                let nodata_pct =
                    compute_nodata_pct(&raw_f32, eff_bands, chip.height, chip.width);
                if nodata_pct > nodata_max_pct {
                    return Ok(None);
                }

                let tensor_bytes = match format {
                    PatchFormat::Npy => wrap_raw_f32_as_npy_with_mask(
                        raw_f32,
                        eff_bands,
                        chip.height,
                        chip.width,
                        return_mask,
                    ),
                    PatchFormat::Safetensors => encode_safetensors_f32(
                        &raw_f32,
                        eff_bands,
                        chip.height,
                        chip.width,
                        return_mask,
                    ),
                };

                let eff_band_names: Vec<String> = if bnames.len() == eff_bands {
                    (*bnames).clone()
                } else {
                    (1..=eff_bands).map(|i| format!("b{i}")).collect()
                };
                let x_res = (chip.bbox[2] - chip.bbox[0]) / f64::from(chip.width.max(1));
                let y_res = (chip.bbox[3] - chip.bbox[1]) / f64::from(chip.height.max(1));
                let transform = [x_res, 0.0, chip.bbox[0], 0.0, -y_res, chip.bbox[3]];
                let meta_json = serde_json::json!({
                    "index": chip.orig_idx,
                    "morton_rank": chip.morton_rank,
                    "epsg": chip.dst_epsg,
                    "bbox": chip.bbox,
                    "wgs84_bbox": chip.wgs84_bbox,
                    "transform": transform,
                    "width": chip.width,
                    "height": chip.height,
                    "bands": eff_bands,
                    "band_names": eff_band_names,
                    "nodata_pct": nodata_pct,
                    "format": format.ext(),
                    "return_mask": return_mask,
                })
                .to_string();

                let tensor_name = format!("{:06}.{}", chip.orig_idx, format.ext());
                let json_name = format!("{:06}.json", chip.orig_idx);
                let pair = encode_ustar_sample_pair(
                    &tensor_name,
                    &tensor_bytes,
                    &json_name,
                    meta_json.as_bytes(),
                    0,
                )
                .map_err(std::io::Error::other)?;
                Ok(Some(pair))
            }
        })
        .buffered(concurrency);

    // Emit each non-skipped chip pair immediately, appending the mandatory 1024-byte zero EOF
    // trailer ONLY on clean completion (never after an `Err` abort under `on_error="fail"`).
    struct TarState<S> {
        inner: Pin<Box<S>>,
        finished: bool,
    }
    let st = TarState {
        inner: Box::pin(chip_stream),
        finished: false,
    };
    Box::pin(stream::unfold(st, |mut st| async move {
        if st.finished {
            return None;
        }
        loop {
            match st.inner.next().await {
                Some(Ok(Some(chunk))) => return Some((Ok(chunk), st)),
                Some(Ok(None)) => continue,
                Some(Err(e)) => {
                    st.finished = true;
                    return Some((Err(e), st));
                }
                None => {
                    st.finished = true;
                    return Some((Ok(ustar_eof_trailer()), st));
                }
            }
        }
    }))
}
