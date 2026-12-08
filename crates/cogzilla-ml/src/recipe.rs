//! Declarative multi-modal GeoAI dataset recipe (`dataset.json` or simple `dataset.toml`).

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use cogzilla_tiler::ResampleMode;
use serde::{Deserialize, Deserializer, Serialize};

use crate::MlError;

/// Currently supported dataset recipe schema version.
pub const SUPPORTED_RECIPE_VERSION: u32 = 1;

/// Supported raster/dataset source kinds for a [`ModalitySpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModalityKind {
    #[default]
    Cog,
    Zarr,
    Stac,
    Mosaic,
}

impl ModalityKind {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cog => "cog",
            Self::Zarr => "zarr",
            Self::Stac => "stac",
            Self::Mosaic => "mosaic",
        }
    }
}

impl fmt::Display for ModalityKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModalityKind {
    type Err = MlError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cog" => Ok(Self::Cog),
            "zarr" => Ok(Self::Zarr),
            "stac" => Ok(Self::Stac),
            "mosaic" => Ok(Self::Mosaic),
            other => Err(MlError::InvalidArgument(format!(
                "unsupported modality kind {other:?} (expected one of: cog, zarr, stac, mosaic)"
            ))),
        }
    }
}

impl<'de> Deserialize<'de> for ModalityKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        ModalityKind::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

/// Multi-modal dataset recipe driving `cogzilla-ml chip`, `pipe`, and `stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetRecipe {
    /// Optional recipe schema version (currently only `1` is supported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    /// Named raster/covariate modalities evaluated onto every manifest `GeoBox`.
    #[serde(default)]
    pub modalities: Vec<ModalitySpec>,
    /// Optional vector label source burned on-the-fly via `cogzilla_zonal::burn_zones_to_grid`.
    #[serde(default)]
    pub labels: Option<LabelSpec>,
}

/// A single input raster/derived modality.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalitySpec {
    /// Logical modality name (e.g. `"image"`, `"dem"`, `"sar"`, `"era5"`).
    pub name: String,
    /// Source kind: `"cog"`, `"zarr"`, `"stac"`, or `"mosaic"` (defaults to `"cog"`).
    #[serde(default)]
    pub kind: ModalityKind,
    /// Primary URI (COG path/URL, Zarr store, STAC item, or GeoParquet catalog).
    pub uri: String,
    /// Optional 1-based band indices (empty => all bands). Accepts canonical `bidx` or legacy
    /// alias `bands` (#973).
    #[serde(default, alias = "bidx")]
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
    /// Optional SAR speckle filter (`"lee"`, `"refined_lee"`, `"frost"`, `"gamma_map"`).
    #[serde(default)]
    pub sar_filter: Option<String>,
    /// Resampling mode (any canonical [`ResampleMode`] name such as `"nearest"`, `"bilinear"`,
    /// `"cubic"`, `"cubic_spline"`, `"lanczos"`, `"average"`, `"mode"`, `"gauss"`, `"rms"`,
    /// `"min"`, `"max"`, `"med"`, `"q1"`, `"q3"`, `"sum"`, or backwards-compatible aliases
    /// `"near"`, `"linear"`, `"cubicspline"`, `"avg"`, `"median"`). Accepts canonical
    /// `resampling` or legacy aliases `resample` / `reproject` (#973).
    #[serde(default = "default_resample", alias = "resampling", alias = "reproject")]
    pub resample: String,
    /// Optional nodata override.
    #[serde(default)]
    pub nodata: Option<f64>,
    /// Apply scale/offset unscaling when reading.
    #[serde(default)]
    pub unscale: bool,
}

fn default_resample() -> String {
    ResampleMode::Bilinear.as_str().to_string()
}

/// Vector supervision label specification burned onto each patch `GeoBox`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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

/// Validate semantic invariants of a parsed [`DatasetRecipe`].
pub fn validate_recipe(recipe: &DatasetRecipe) -> Result<(), MlError> {
    if let Some(v) = recipe.version
        && v != SUPPORTED_RECIPE_VERSION
    {
        return Err(MlError::InvalidArgument(format!(
            "unsupported recipe version {v} (supported: {SUPPORTED_RECIPE_VERSION})"
        )));
    }
    for m in &recipe.modalities {
        parse_resample_mode(&m.resample)?;
        if m.kind == ModalityKind::Stac
            && m.sar_filter
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(MlError::InvalidArgument(format!(
                "modality '{}': sar_filter is not supported on STAC modalities (use cog or mosaic instead)",
                m.name
            )));
        }
    }
    Ok(())
}

/// Parse a resampling mode string into [`ResampleMode`] using the canonical
/// [`ResampleMode::from_str`] parser.
///
/// Accepts all canonical [`ResampleMode`] names (`nearest`, `bilinear`, `cubic`,
/// `cubic_spline`, `lanczos`, `average`, `mode`, `gauss`, `rms`, `min`, `max`,
/// `med`, `q1`, `q3`, `sum`) and backwards-compatible aliases (`near`, `linear`,
/// `cubicspline`, `avg`, `median`), case-insensitively with surrounding whitespace
/// trimmed.
pub fn parse_resample_mode(s: &str) -> Result<ResampleMode, MlError> {
    ResampleMode::from_str(s).map_err(|e| MlError::InvalidArgument(e.to_string()))
}

/// Load a [`DatasetRecipe`] from a `.json` or `.toml` file.
pub fn load_recipe(path: &Path) -> Result<DatasetRecipe, MlError> {
    let raw = std::fs::read_to_string(path)?;
    let trimmed = raw.trim_start();
    let recipe = if trimmed.starts_with('{') {
        serde_json::from_str(trimmed).map_err(MlError::Json)?
    } else {
        parse_simple_toml_recipe(&raw)?
    };
    validate_recipe(&recipe)?;
    Ok(recipe)
}

const ROOT_KEYS: &[&str] = &["version"];
const MODALITY_KEYS: &[&str] = &[
    "name",
    "kind",
    "uri",
    "bidx",
    "bands",
    "assets",
    "variable",
    "expression",
    "sar_filter",
    "resampling",
    "resample",
    "reproject",
    "nodata",
    "unscale",
];
const LABEL_KEYS: &[&str] = &[
    "uri",
    "mode",
    "attribute",
    "class_map",
    "num_classes",
    "background",
    "fill_value",
    "all_touched",
];

/// Lightweight, zero-dependency parser for declarative `dataset.toml` recipes supporting
/// optional `version = 1`, `[[modalities]]` array-of-tables, and `[labels]` table with
/// string, int, float, bool, and inline array/table values.
///
/// Rejects unknown sections, unknown keys, unsupported versions, unknown modality kinds,
/// and unknown resample modes with line numbers.
pub fn parse_simple_toml_recipe(src: &str) -> Result<DatasetRecipe, MlError> {
    enum Section {
        Root,
        Modality(serde_json::Map<String, serde_json::Value>),
        Labels(serde_json::Map<String, serde_json::Value>),
    }

    let mut root_version: Option<serde_json::Value> = None;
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

    for (idx, raw_line) in src.lines().enumerate() {
        let lineno = idx + 1;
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
        if line.starts_with('[') {
            return Err(MlError::InvalidArgument(format!(
                "unknown recipe section {line:?} at line {lineno} (expected [[modalities]] or [labels])"
            )));
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(MlError::InvalidArgument(format!(
                "invalid TOML recipe syntax at line {lineno}: {line:?}"
            )));
        };
        let key = k_raw.trim();
        let val = parse_toml_value(v_raw.trim(), lineno)?;
        match &mut current {
            Section::Root => {
                if !ROOT_KEYS.contains(&key) {
                    return Err(MlError::InvalidArgument(format!(
                        "unknown root key {key:?} at line {lineno}"
                    )));
                }
                if key == "version" {
                    let Some(v) = val.as_u64() else {
                        return Err(MlError::InvalidArgument(format!(
                            "invalid recipe version at line {lineno}: expected positive integer"
                        )));
                    };
                    if v != u64::from(SUPPORTED_RECIPE_VERSION) {
                        return Err(MlError::InvalidArgument(format!(
                            "unsupported recipe version {v} at line {lineno} (supported: {SUPPORTED_RECIPE_VERSION})"
                        )));
                    }
                    root_version = Some(val);
                }
            }
            Section::Modality(m) => {
                if !MODALITY_KEYS.contains(&key) {
                    return Err(MlError::InvalidArgument(format!(
                        "unknown key {key:?} in [[modalities]] at line {lineno}"
                    )));
                }
                if key == "kind" {
                    let Some(s) = val.as_str() else {
                        return Err(MlError::InvalidArgument(format!(
                            "invalid modality kind at line {lineno}: expected string"
                        )));
                    };
                    if let Err(e) = ModalityKind::from_str(s) {
                        return Err(MlError::InvalidArgument(format!(
                            "{e} at line {lineno}"
                        )));
                    }
                }
                if matches!(key, "resample" | "resampling" | "reproject") {
                    let Some(s) = val.as_str() else {
                        return Err(MlError::InvalidArgument(format!(
                            "invalid resample mode at line {lineno}: expected string"
                        )));
                    };
                    if let Err(e) = parse_resample_mode(s) {
                        return Err(MlError::InvalidArgument(format!(
                            "{e} at line {lineno}"
                        )));
                    }
                }
                m.insert(key.to_string(), val);
            }
            Section::Labels(m) => {
                if !LABEL_KEYS.contains(&key) {
                    return Err(MlError::InvalidArgument(format!(
                        "unknown key {key:?} in [labels] at line {lineno}"
                    )));
                }
                m.insert(key.to_string(), val);
            }
        }
    }
    flush(current, &mut modalities, &mut labels);

    let mut root = serde_json::Map::new();
    if let Some(v) = root_version {
        root.insert("version".into(), v);
    }
    root.insert("modalities".into(), serde_json::Value::Array(modalities));
    if let Some(l) = labels {
        root.insert("labels".into(), serde_json::Value::Object(l));
    }
    let recipe: DatasetRecipe =
        serde_json::from_value(serde_json::Value::Object(root)).map_err(MlError::Json)?;
    validate_recipe(&recipe)?;
    Ok(recipe)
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

#[cfg(test)]
mod tests;
