//! Declarative multi-modal GeoAI dataset recipe (`dataset.json` or simple `dataset.toml`).

use std::collections::HashMap;
use std::path::Path;

use cogzilla_kernel::ResampleMode;
use serde::{Deserialize, Serialize};

use crate::MlError;

/// Multi-modal dataset recipe driving `cogzilla-ml chip`, `pipe`, and `stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetRecipe {
    /// Named raster/covariate modalities evaluated onto every manifest `GeoBox`.
    #[serde(default)]
    pub modalities: Vec<ModalitySpec>,
    /// Optional vector label source burned on-the-fly via `cogzilla_zonal::burn_zones_to_grid`.
    #[serde(default)]
    pub labels: Option<LabelSpec>,
}

/// A single input raster/derived modality.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModalitySpec {
    /// Logical modality name (e.g. `"image"`, `"dem"`, `"sar"`, `"era5"`).
    pub name: String,
    /// Source kind: `"cog"`, `"stac"`, `"mosaic"`, `"zarr"`, `"dem"`, `"sar"`, `"expr"`.
    #[serde(default = "default_kind_cog")]
    pub kind: String,
    /// Primary URI (COG path/URL, Zarr store, STAC item, or GeoParquet catalog).
    pub uri: String,
    /// Optional 1-based band indices (empty => all bands).
    #[serde(default)]
    pub bands: Vec<u16>,
    /// Optional asset names for STAC/mosaic modalities.
    #[serde(default)]
    pub assets: Vec<String>,
    /// Optional Zarr variable name.
    #[serde(default)]
    pub variable: Option<String>,
    /// Optional band-math / focal expression (`cogzilla_kernel::ExprProgram`).
    #[serde(default)]
    pub expression: Option<String>,
    /// Optional DEM algorithm (`"slope"`, `"aspect"`, `"hillshade"`, `"tpi"`, `"tri"`, `"svf"`).
    #[serde(default)]
    pub dem_algorithm: Option<String>,
    /// Optional SAR speckle filter (`"lee"`, `"refined_lee"`, `"frost"`, `"gamma_map"`).
    #[serde(default)]
    pub sar_filter: Option<String>,
    /// Resampling mode (`"nearest"`, `"bilinear"`, `"cubic"`, `"lanczos"`, `"average"`).
    #[serde(default = "default_resample")]
    pub resample: String,
    /// Optional nodata override.
    #[serde(default)]
    pub nodata: Option<f64>,
    /// Apply scale/offset unscaling when reading.
    #[serde(default)]
    pub unscale: bool,
}

fn default_kind_cog() -> String {
    "cog".to_string()
}

fn default_resample() -> String {
    "bilinear".to_string()
}

/// Vector supervision label specification burned onto each patch `GeoBox`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelSpec {
    /// Path or URI to GeoParquet, FlatGeobuf, or GeoJSON vector labels.
    pub uri: String,
    /// Burn mode: `"constant"`, `"class_id"`, `"instance_id"`, `"fractional"`.
    #[serde(default = "default_burn_mode")]
    pub mode: String,
    /// Feature attribute holding class ID or name (for `"class_id"` / `"fractional"`).
    #[serde(default)]
    pub attribute: Option<String>,
    /// Optional string class-name -> integer ID mapping.
    #[serde(default)]
    pub class_map: Option<HashMap<String, i32>>,
    /// Number of classes for `"fractional"` mode.
    #[serde(default = "default_num_classes")]
    pub num_classes: usize,
    /// Background class ID (default `0`).
    #[serde(default)]
    pub background: i32,
    /// Foreground constant fill value for `"constant"` mode (default `1`).
    #[serde(default = "default_fill_value")]
    pub fill_value: i32,
    /// Whether to burn all touched pixels (default `false`).
    #[serde(default)]
    pub all_touched: bool,
}

fn default_burn_mode() -> String {
    "constant".to_string()
}

fn default_num_classes() -> usize {
    1
}

fn default_fill_value() -> i32 {
    1
}

/// Parse a resampling mode string into [`ResampleMode`].
pub fn parse_resample_mode(s: &str) -> Result<ResampleMode, MlError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nearest" | "near" => Ok(ResampleMode::Nearest),
        "bilinear" | "linear" => Ok(ResampleMode::Bilinear),
        "cubic" => Ok(ResampleMode::Cubic),
        "cubicspline" | "cubic_spline" => Ok(ResampleMode::CubicSpline),
        "lanczos" => Ok(ResampleMode::Lanczos),
        "average" | "avg" => Ok(ResampleMode::Average),
        "mode" => Ok(ResampleMode::Mode),
        "gauss" => Ok(ResampleMode::Gauss),
        "min" => Ok(ResampleMode::Min),
        "max" => Ok(ResampleMode::Max),
        "med" | "median" => Ok(ResampleMode::Med),
        other => Err(MlError::InvalidArgument(format!(
            "unsupported resample mode {other:?}"
        ))),
    }
}

/// Load a [`DatasetRecipe`] from a `.json` or `.toml` file.
pub fn load_recipe(path: &Path) -> Result<DatasetRecipe, MlError> {
    let raw = std::fs::read_to_string(path)?;
    let trimmed = raw.trim_start();
    if trimmed.starts_with('{') {
        serde_json::from_str(trimmed).map_err(MlError::Json)
    } else {
        parse_simple_toml_recipe(&raw)
    }
}

/// Lightweight, zero-dependency parser for declarative `dataset.toml` recipes supporting
/// `[[modalities]]` array-of-tables and `[labels]` table with string, int, float, bool, and
/// inline array/table values.
pub fn parse_simple_toml_recipe(src: &str) -> Result<DatasetRecipe, MlError> {
    enum Section {
        Root,
        Modality(serde_json::Map<String, serde_json::Value>),
        Labels(serde_json::Map<String, serde_json::Value>),
    }

    let mut modalities = Vec::new();
    let mut labels: Option<serde_json::Map<String, serde_json::Value>> = None;
    let mut current = Section::Root;

    let flush = |sec: Section,
                 mods: &mut Vec<serde_json::Value>,
                 lbl: &mut Option<serde_json::Map<String, serde_json::Value>>| {
        match sec {
            Section::Root => {}
            Section::Modality(m) => mods.push(serde_json::Value::Object(m)),
            Section::Labels(m) => *lbl = Some(m),
        }
    };

    for (lineno, raw_line) in src.lines().enumerate() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[modalities]]" {
            flush(current, &mut modalities, &mut labels);
            current = Section::Modality(serde_json::Map::new());
            continue;
        }
        if line == "[labels]" {
            flush(current, &mut modalities, &mut labels);
            current = Section::Labels(serde_json::Map::new());
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(MlError::InvalidArgument(format!(
                "invalid TOML recipe syntax at line {}: {line:?}",
                lineno + 1
            )));
        };
        let key = k_raw.trim().to_string();
        let val = parse_toml_value(v_raw.trim(), lineno + 1)?;
        match &mut current {
            Section::Modality(m) | Section::Labels(m) => {
                m.insert(key, val);
            }
            Section::Root => {}
        }
    }
    flush(current, &mut modalities, &mut labels);

    let mut root = serde_json::Map::new();
    root.insert("modalities".into(), serde_json::Value::Array(modalities));
    if let Some(l) = labels {
        root.insert("labels".into(), serde_json::Value::Object(l));
    }
    serde_json::from_value(serde_json::Value::Object(root)).map_err(MlError::Json)
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '#' {
            return &line[..i];
        }
    }
    line
}

fn parse_toml_value(s: &str, lineno: usize) -> Result<serde_json::Value, MlError> {
    if s.starts_with('"') || s.starts_with('[') || s.starts_with('{') || s == "true" || s == "false" {
        return serde_json::from_str(s).map_err(|e| {
            MlError::InvalidArgument(format!("invalid TOML value at line {lineno}: {e}"))
        });
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(serde_json::Value::from(i));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Ok(serde_json::Value::from(f));
    }
    Err(MlError::InvalidArgument(format!(
        "unsupported TOML value at line {lineno}: {s:?}"
    )))
}
